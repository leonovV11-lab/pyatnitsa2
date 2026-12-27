"""Refit V10 in chronological order. Requires the historical V8 inputs and forecasts.

python research_launch_cash_fit.py ROOT --first 0 --stop 103
python research_launch_cash_fit.py ROOT --first 103 --stop 104
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

import research_launch_learn as v8
from research_launch_cash_model import (
    ARMS,
    LABELS,
    design,
    fit,
    history,
    schema,
    targets,
)
from research_launch_context import stack, universe
from research_launch_model import examples, identity, inputs, labeled
from research_launch_panel import load_week, monday, read_npz, safe_npz, weekfile
from research_launch_position import panel
from research_launch_tail import write

FIELDS = (*LABELS, "market_net", "positive_if_filled")
VERSION = "cash-v10.1"


def location(root, w):
    if not -16 <= w <= 103:
        raise ValueError("outside the available history")
    if w < 100:
        return root / "study"
    return root / ("extra8" if w < 103 else "stub10") / "study"


def transforms(w):
    return ("portable", "spot") if w == 103 else ARMS


def validate(w, obs, data):
    if set(data) != set(transforms(w)):
        raise ValueError("missing forecast")
    for record in data.values():
        if set(record) != set(FIELDS):
            raise ValueError("missing field")
        for name, v in record.items():
            if (
                v.shape != obs["tick"].shape
                or np.isinf(v).any()
                or (name != "positive_if_filled" and not np.isfinite(v).all())
            ):
                raise ValueError("missing values or shape mismatch")
            if name not in ("net", "market_net") and (np.any(v < 0) or np.any(v > 1)):
                raise ValueError("invalid probability")
        fill = record["filled"]
        given = record["positive_if_filled"]
        if (
            np.any(record["positive"] > fill)
            or np.any(record["stop"] > fill)
            or not np.array_equal(np.isnan(given), fill == 0)
            or not np.allclose(
                fill * np.nan_to_num(given), record["positive"], rtol=0, atol=1e-12
            )
        ):
            raise ValueError("inconsistent probabilities")


def save(folder, w, obs, results):
    validate(w, obs, results)
    flat = {
        a + "_" + key: value for a, d in results.items() for key, value in d.items()
    }
    safe_npz(
        folder / weekfile(w),
        keys=identity(obs),
        version=VERSION,
        week=w,
        train=list(history(w)),
        **flat,
    )


def predictions(folder, w, obs):
    raw = read_npz(folder / weekfile(w))
    if (
        raw["version"].item() != VERSION
        or raw["keys"].item() != identity(obs)
        or int(raw["week"]) != w
        or not np.array_equal(raw["train"], list(history(w)))
    ):
        raise ValueError("changed decision data or training interval")
    result = {k: {f: raw[k + "_" + f] for f in FIELDS} for k in transforms(w)}
    validate(w, obs, result)
    return result


def v8_path(root, w):
    if w < 100:
        return root / ("fit_a8" if w < 52 else "fit_b8"), root / "context8"
    if w < 103:
        return root / "extra8" / "fit", root / "extra8" / "context"
    raise ValueError("the incomplete new period has no precomputed heads")


def raw_forecasts(root, w, obs):
    folder, context = v8_path(root, w)
    raw = v8.get_raw(folder, w, obs, v8.context_hash(context)[0])
    return {k: v8.materialize(obs, raw, k) for k in ("all", "tape")}


def first_stage(root, w, obs):
    """Refit the existing tape-only V8 arm. No external carry-forward into D."""
    if w not in (102, 103):
        raise ValueError("expected the last full week or the six-day study")
    hist = []
    xs = []
    ys = []
    pins = {}
    for week in range(w - 27, w - 1):
        example = labeled(load_week(location(root, week), week))
        _, ctx = v8_path(root, week)
        if ctx not in pins:
            pins[ctx] = v8.context_hash(ctx)[1]
        c = v8.read_context(ctx, week, pins[ctx])
        v8._check(week, example, c)
        idx, out = v8.aggregate(example)
        hist.append(example)
        xs.append(c["spot"][idx])
        ys.append(out)
    times, _, parts, _, bg = universe(location(root, w), w, w + 1)
    if parts[0][1] != identity(obs):
        raise ValueError("decision snapshot changed")
    x, y, weight = examples(hist)
    common = v8.ridge(np.concatenate(xs), np.concatenate(ys), stack(bg, times.shape))
    coin = v8.trees(x, y[:, [0, 1, 3]], weight, obs["features"])
    return v8.attach(obs, coin, common)


def transfer(root, folder):
    old = inputs(load_week(location(root, 102), 102))
    reference = raw_forecasts(root, 102, old)["tape"]
    shadow = first_stage(root, 102, old)
    np.testing.assert_allclose(reference, shadow, rtol=0.0, atol=1e-12)
    obs = inputs(load_week(location(root, 103), 103))
    data = first_stage(root, 103, obs)
    safe_npz(
        folder / "tape_transfer.npz",
        keys=identity(obs),
        tape=data,
        train=list(range(76, 102)),
        comparable=reference.size,
        max_error=np.max(np.abs(reference - shadow)),
    )
    print(
        "Spot transfer compared",
        reference.size,
        np.max(np.abs(reference - shadow)),
        flush=True,
    )
    return data


def datasets(w, obs, heads, pos, arms):
    output = {}
    for k in arms:
        pred = heads["tape" if k in ("portable", "spot") else "all"]
        output[k] = design(obs, pred, pos if k in ("full", "portable") else None)
    return output


def run(root: Path, first: int, stop: int):
    if not (0 <= first < stop <= 103 or (first, stop) == (103, 104)):
        raise ValueError("separate the incomplete interval")
    folder = root / "cash10" / "fit"
    folder.mkdir(parents=True, exist_ok=True)
    partial = first == 103
    pos, coverage = panel(root, partial)
    future = transfer(root, folder) if partial else None
    cases = transforms(first)
    past: dict[int, dict] = {}
    files = {}
    for w in range(history(first).start, stop):
        if w >= first:
            for u in list(past):
                if u < history(w).start:
                    del past[u]
        rows = load_week(location(root, w), w)
        obs = inputs(rows)
        heads = raw_forecasts(root, w, obs) if w < 103 else {"tape": future}
        selected = datasets(w, obs, heads, pos[w], cases)
        if w >= first:
            results = {}
            for arm in cases:
                prior = {k: past[k][arm] for k in history(w)}
                results[arm] = fit(w, prior, selected[arm])
            save(folder, w, obs, results)
            predictions(folder, w, obs)
            name = weekfile(w)
            files[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
            print(w, monday(w), len(obs["asset"]), flush=True)
        # The just-scored outcomes can only join a later training fold.
        if w + 2 < stop:
            labels = targets(rows)
            past[w] = {k: (selected[k], labels) for k in cases}
        del rows, obs, heads, selected
    write(
        folder / f"manifest_{first}_{stop}.json",
        {
            "first": first,
            "stop": stop,
            "version": VERSION,
            "coverage_including_warmup": coverage,
            "input_columns": schema(True),
            "sha256": files,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    args = p.parse_args()
    run(args.root, args.first, args.stop)

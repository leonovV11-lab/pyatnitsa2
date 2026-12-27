"""Offline V8. Separate time-level returns from cross-asset differences.

The data layer aligns only already available information. Fitting sees a
bounded history with a one-week embargo. No service calls or bot imports.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from research_launch_context import PER
from research_launch_model import (
    SETTINGS,
    assessment,
    combine,
    examples,
    groups,
    identity,
    inputs,
    labeled,
    training,
    transform,
    validation,
)
from research_launch_panel import STEP, load_week, monday, read_npz, safe_npz, weekfile

PRIMARY = ("all", "tape", "no_rates", "no_network", "no_macro", "no_news", "delay")
SUPPLEMENT = ("gdelt", "gpr", "both")
MODELS = (*PRIMARY, *SUPPLEMENT)
EXTERNAL = ("rates", "network", "macro", "news")
MARKET = ("spot", *EXTERNAL, *("delay_" + k for k in EXTERNAL), "gdelt", "gpr")
VERSION = "context-v8.1"


def layers(arm):
    if arm not in MODELS:
        raise ValueError("unregistered comparison")
    cols = ["spot"]
    if arm != "tape":
        for k in EXTERNAL:
            if arm != "no_" + k:
                cols.append("delay_" + k if arm == "delay" else k)
    if arm in ("gdelt", "both"):
        cols.append("gdelt")
    if arm in ("gpr", "both"):
        cols.append("gpr")
    return cols


def asset_columns(arm):
    cols = layers(arm)
    mapping = {
        "rates": "pay",
        "news": "mentions",
        "delay_rates": "delay_pay",
        "delay_news": "delay_mentions",
    }
    return tuple(mapping[k] for k in cols if k in mapping)


def market(z, arm):
    blocks = [z[k] for k in layers(arm)]
    if any(b.ndim != 2 or len(b) != PER or np.isinf(b).any() for b in blocks):
        raise ValueError("bad market inputs")
    return np.column_stack(blocks)


def instrument(x, z, arm):
    arrays = [x["features"], *(z[k] for k in asset_columns(arm))]
    if any(
        a.ndim != 2 or len(a) != len(x["asset"]) or np.isinf(a).any() for a in arrays
    ):
        raise ValueError("bad instrument inputs")
    return np.column_stack(arrays)


def ridge(x, y, test):
    """Normalize on train only. A missing observation retains its own flag."""
    if (
        x.ndim != 2
        or y.ndim != 2
        or test.ndim != 2
        or not len(y)
        or len(x) != len(y)
        or x.shape[1] != test.shape[1]
        or np.isinf(x).any()
        or np.isinf(test).any()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid ridge inputs")
    x = np.column_stack((x, np.isnan(x))).astype(float)
    test = np.column_stack((test, np.isnan(test))).astype(float)
    m = np.nansum(x, axis=0) / np.maximum(np.isfinite(x).sum(axis=0), 1)
    train = np.where(np.isfinite(x), x - m, 0.0)
    scale = np.sqrt(np.mean(train**2, axis=0))
    active = scale > 1e-10
    center = y.mean(axis=0)
    if not active.any():
        return np.broadcast_to(center, (len(test), len(center))).copy()
    a = np.clip(train[:, active] / scale[active], -5, 5)
    b = np.clip(
        np.where(np.isfinite(test), test - m, 0.0)[:, active] / scale[active], -5, 5
    )
    mean = a.mean(axis=0)
    a -= mean
    weights = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * len(y), a.T @ (y - center))
    return center + (b - mean) @ weights


def aggregate(x):
    """Exactly one equally weighted observation per nonempty decision instant."""
    keys = []
    y = []
    for rows in groups(x["tick"]):
        tick = int(x["tick"][rows.start])
        if tick < 0 or tick % STEP or tick >= PER * STEP:
            raise ValueError("invalid four-hour time")
        keys.append(tick // STEP)
        net = x["net"][rows]
        y.append(
            (
                x["early"][rows].mean(),
                np.mean(net > 0),
                np.clip(net, -0.10, 0.15).mean(),
            )
        )
    return np.array(keys, dtype=int), np.asarray(y, dtype=float).reshape(-1, 3)


def trees(x, y, weight, test):
    gbm = importlib.import_module("lightgbm")
    if gbm.__version__ != "4.6.0":
        raise RuntimeError("expected offline LightGBM 4.6.0")
    if not len(test):
        return np.empty((0, 3))
    sample = gbm.Dataset(np.ascontiguousarray(x), weight=weight, params=dict(SETTINGS))
    out = np.empty((len(test), 3))
    for i in range(3):
        opts = {**SETTINGS, "objective": "binary" if i < 2 else "regression"}
        sample.set_label(np.ascontiguousarray(y[:, i]))
        model = gbm.train(opts, sample, num_boost_round=60)
        out[:, i] = model.predict(test, num_threads=2)
        del model
    return out


def attach(obs, raw, common):
    """Combine the two forecasts within each instant, never across future ticks."""
    ticks = obs["tick"]
    if (
        raw.shape != (len(ticks), 3)
        or common.ndim != 2
        or common.shape[1] != 3
        or not np.isfinite(common).all()
        or not np.isfinite(raw).all()
    ):
        raise ValueError("invalid model predictions")
    heads = np.empty((len(ticks), 4))
    for rows in groups(ticks):
        part = raw[rows]
        centered = part - part.mean(axis=0)
        base = common[int(ticks[rows.start]) // STEP]
        heads[rows, :2] = np.clip(base[:2] + centered[:, :2], 0, 1)
        # combine() averages the absolute mean and relative deviation in V6.
        # With the same centered residual in both terms its output here is
        # exactly the market return plus the selected asset's deviation.
        heads[rows, 2] = base[2] + centered[:, 2]
        heads[rows, 3] = centered[:, 2]
    return heads


def _check(w, x, z):
    if int(z["week"]) != w or str(z["keys"].item()) != identity(x):
        raise ValueError("context does not match this spot decision panel")


def fit(w, hist, obs, z):
    """Share an asset fit only for controls with identical asset features."""
    if set(hist) != set(training(w)):
        raise ValueError("history must match the embargo")
    _check(w, obs, z)
    batch = []
    for u in training(w):
        x, c = hist[u]
        _check(u, x, c)
        keys, targets = aggregate(x)
        batch.append((x, c, keys, targets))
    mat_y = np.concatenate([b[3] for b in batch])
    _, y, weight = examples([b[0] for b in batch])
    del _
    indiv = {}
    result = {}
    for arm in MODELS:
        train = np.concatenate([market(b[1], arm)[b[2]] for b in batch])
        common = ridge(train, mat_y, market(z, arm))
        signature = asset_columns(arm)
        if signature not in indiv:
            data = np.concatenate([instrument(b[0], b[1], arm) for b in batch])
            indiv[signature] = trees(
                data, y[:, [0, 1, 3]], weight, instrument(obs, z, arm)
            )
            del data
        # Save the time-level forecasts and a single raw vector per
        # unique configuration. All asset rows can be recovered exactly.
        result["market_" + arm] = common
    for key, values in indiv.items():
        result["coin_" + "_".join(key)] = values
    return result


def read_context(folder: Path, w: int, pins):
    filename = weekfile(w)
    f = folder / filename
    if f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest() != pins[filename]:
        raise ValueError("external feature file changed")
    return read_npz(f)


def get_raw(dest: Path, w, obs, ctx_digest):
    d = read_npz(dest / weekfile(w))
    _check(w, obs, d)
    if (
        str(d["protocol"].item()) != VERSION
        or str(d["context"].item()) != ctx_digest
        or not np.array_equal(d["train"], list(training(w)))
    ):
        raise ValueError("unexpected inputs or training range")
    return d


def context_hash(folder: Path):
    blob = (folder / "manifest.json").read_bytes()
    return hashlib.sha256(blob).hexdigest(), json.loads(blob)["week_sha256"]


def run(panel: Path, features: Path, dest: Path, first: int, stop: int):
    """Generate strictly prospective raw heads. Each run repeats the shadow weeks."""
    if not 0 <= first < stop <= 103:
        raise ValueError("unsupported interval")
    digest, pins = context_hash(features)
    history: dict[int, Any] = {}
    for w in range(first - 5, stop):
        for old in list(history):
            if old < training(w).start:
                del history[old]
        for u in training(w):
            if u not in history:
                history[u] = (
                    labeled(load_week(panel, u)),
                    read_context(features, u, pins),
                )
        obs = inputs(load_week(panel, w))
        data = fit(w, history, obs, read_context(features, w, pins))
        safe_npz(
            dest / weekfile(w),
            week=w,
            train=list(training(w)),
            keys=identity(obs),
            context=digest,
            protocol=VERSION,
            **data,
        )
        print(monday(w), len(history), len(obs["asset"]), flush=True)


def materialize(obs, raw, arm):
    return attach(
        obs, raw["coin_" + "_".join(asset_columns(arm))], raw["market_" + arm]
    )


def forecast(obs, raw, w, prior, arm):
    if set(prior) != set(validation(w)):
        raise ValueError("invalid calibration weeks")
    history = {}
    for u in validation(w):
        example, r = prior[u]
        history[u] = assessment(example, combine(example, materialize(example, r, arm)))
    return transform(obs, materialize(obs, raw, arm), history, w)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "context", "dest"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    args = parser.parse_args()
    run(args.panel, args.context, args.dest, args.first, args.stop)

"""Predeclared March-May 2024 transfer on pre-existing spot methods.

python research_launch_transfer.py ROOT overlap
python research_launch_transfer.py ROOT prepare
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import research_launch_data as raw
from research_launch_capacity import prepare
from research_launch_capacity_compact import inspect, verify
from research_launch_context import PER, spot
from research_launch_features import snapshot
from research_launch_horizon import CUT, TICKS, assemble
from research_launch_horizon_model import digest, get
from research_launch_learn import context_hash, read_context
from research_launch_model import groups, identity
from research_launch_panel import (
    COLUMNS,
    STEP,
    WEEK,
    mark_data,
    read_npz,
    safe_npz,
    start,
    weekfile,
)
from research_launch_paths import targets
from research_launch_tail import write

DAYS = range(-59, -31)
ACTIVE = range(-43, -31)
REFERENCE = 10


def history(w):
    if w not in ACTIVE:
        raise ValueError("outside earlier transfer")
    return range(max(DAYS.start, w - 27), w - 1)


def interval(archive, w, weeks=1):
    """Only prior and evaluation weeks, aligned to 00:00 MSK in 5-minute units."""
    if not 1 <= weeks <= 3:
        raise ValueError("read up to three adjacent weeks")
    names = archive.names
    pos = int(start(w - 1).timestamp()) // 300
    stop = pos + (1 + weeks) * WEEK
    block = np.empty((len(names), stop - pos, 9))
    live = np.zeros(len(names), bool)
    mapping = {name: i for i, name in enumerate(names)}
    clock = pos
    while clock < stop:
        month = datetime.fromtimestamp(clock * 300, UTC).strftime("%Y-%m")
        origin, count = raw._calendar(month)
        offset = origin // 300 - pos
        seen = set()
        for name, slots, values in archive.items(month):
            if (
                name in seen
                or np.any(slots < 0)
                or np.any(slots >= count)
                or np.any(np.diff(slots) <= 0)
                or values.shape != (len(slots), 9)
            ):
                raise ValueError("invalid historical clock or duplicate symbol")
            seen.add(name)
            j = mapping[name]
            if not live[j]:
                block[j].fill(np.nan)
                live[j] = True
            left, right = np.searchsorted(slots, [-offset, stop - pos - offset])
            block[j, slots[left:right] + offset] = values[left:right]
        clock = origin // 300 + count
    ids = np.flatnonzero(live).astype(np.int32)
    for i, j in enumerate(ids):
        if i != j:
            block[i] = block[j]
    return names, ids, block[: len(ids)].transpose(1, 0, 2)


def sample(w, names, ids, x, *, clock=TICKS):
    if x.shape != (2 * WEEK, len(ids), 9):
        raise ValueError("two chronological weeks required")
    # Match the contiguous time-major arrays used in the original archive.
    # A strided reduction can otherwise alter the low bits of spot features.
    x = np.ascontiguousarray(x)
    chunks = []
    coverage = np.zeros((PER, len(names)), np.uint8)
    tape = {}
    for t in clock:
        past = x[t : t + WEEK].view()
        past.setflags(write=False)
        state = snapshot(past)
        live = state["market"]
        if not live.any():
            raise ValueError("missing market")
        assets = ids[live].astype(np.int16)
        selected = state["eligible"][live]
        features = np.column_stack([state[k][live] for k in COLUMNS])
        chunks.append(
            {
                "tick": np.full(len(assets), t, np.int16),
                "asset": assets,
                "eligible": selected,
                "features": features,
                "reference": past[-1, live, 3],
                "turnover": past[-12:, live, 5].sum(0),
            }
        )
        coverage[t // STEP, ids] = np.isfinite(past[-1, :, 3]).astype(np.uint8)
        coverage[t // STEP, assets] = 2 + selected.astype(np.uint8)
        tape[t // STEP] = list(
            spot(features, assets, names, int(start(w).timestamp()) + t * 300).values()
        )
    panel = {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    panel.update(week=np.array(w), names=np.asarray(names))
    rows = assemble(panel, x, ids, prediction_only=True, clock=clock)
    market = np.full((PER, len(tape[0])), np.nan)
    for k, v in tape.items():
        market[k] = v
    context = {
        "spot": market,
        "keys": np.array(rows["parent"]),
        "week": np.array(w),
        "coverage": coverage,
    }
    # Only after freezing the historical inputs do we open the remaining path.
    data = prepare(rows, ids, x, clock=clock)
    early = []
    extra = []
    for part in groups(rows["tick"]):
        t = int(rows["tick"][part.start])
        col = np.searchsorted(ids, rows["asset"][part])
        bars = x[WEEK + t : WEEK + CUT + 9, col]
        ref = rows["reference"][part]
        result = targets(bars, ref)
        early.append(result["early"])
        extra.append(result["change24"])
        inspect(
            x[WEEK + t - 12 : WEEK + t, col],
            bars,
            ref,
            data["budget"][part],
            data["flow"][part],
            {
                k: data[k][part]
                for k in ("entry_price", "entry_cap", "due", "net", "unfilled")
            },
        )
    rows["early"] = np.concatenate(early)
    rows["change24"] = np.concatenate(extra)
    return rows, data, context


class Overlap:
    """Old V13 week from a single already-pinned archive month."""

    def __init__(self, root, names):
        self.root = root
        self.names = names

    def items(self, month):
        from research_launch_tapes import _PINS, _pins

        if month != "2025-03":
            raise ValueError("wrong overlap month")
        pins = _pins(self.root / "raw" / month, _PINS["raw/" + month])
        for sym, sha in sorted(pins.items()):
            yield sym, *raw._decode(self.root / "raw", sym, month, sha)


def overlap(root):
    w = REFERENCE
    panel = root / "horizon12" / "panel"
    pins = json.loads((panel / "manifest_-16_103.json").read_bytes())
    orig = get(panel, w, pins)
    names = tuple(orig["names"].tolist())
    _, ids, bars = interval(Overlap(root, names), w)
    a, d, c = sample(w, names, ids, bars)
    for k in (
        "tick",
        "asset",
        "turnover",
        "reference",
        "features",
        "momentum",
        "background",
        "early",
    ):
        np.testing.assert_allclose(a[k], orig[k], rtol=1e-12, atol=1e-12)
    expected = read_npz(root / "capacity13" / "panel" / weekfile(w))
    if identity(a) != identity(orig):
        for key in ("tick", "asset", "turnover", "features"):
            print(
                key,
                a[key].dtype,
                orig[key].dtype,
                np.max(np.abs(a[key] - orig[key])),
                flush=True,
            )
        raise ValueError("input identity changed")
    verify(d, expected)
    ctx = root / "context8"
    selected = np.array(TICKS) // STEP
    np.testing.assert_allclose(
        c["spot"][selected],
        read_context(ctx, w, context_hash(ctx)[1])["spot"][selected],
        equal_nan=True,
        rtol=1e-12,
        atol=1e-12,
    )
    destination = root / "holdout13"
    destination.mkdir(exist_ok=True)
    receipt = {
        "week": w,
        "rows": len(a["tick"]),
        "inputs": identity(a),
        "capacity": digest(root / "capacity13" / "panel" / weekfile(w)),
        "reference": pins[weekfile(w)]["sha256"],
    }
    write(destination / "overlap.json", receipt)
    print("matched pre-existing", receipt)


def prepare_series(root):
    from research_launch_holdout_data import Archive

    folder = root / "holdout13"
    proof = json.loads((folder / "overlap.json").read_bytes())
    if proof["week"] != REFERENCE or proof["capacity"] != digest(
        root / "capacity13" / "panel" / weekfile(REFERENCE)
    ):
        raise ValueError("missing reference validation")
    archive = Archive(root)
    out = folder / "study"
    result = {}
    for a in range(DAYS.start, DAYS.stop, 3):
        n = min(3, DAYS.stop - a)
        paths = {
            w: out / "proof" / weekfile(w).replace(".npz", ".json")
            for w in range(a, a + n)
        }
        todo = []
        for w, path in paths.items():
            if path.is_file():
                saved = json.loads(path.read_bytes())
                if saved["source"] != archive.source_sha256:
                    raise ValueError("wrong source")
                for k in ("panel", "support", "context", "mark"):
                    if digest(out / k / weekfile(w)) != saved[k]:
                        raise ValueError("changed transfer data")
                result[weekfile(w)] = saved
            else:
                todo.append(w)
        if not todo:
            continue
        names, ids, series = interval(archive, a, n)
        for w in todo:
            i = (w - a) * WEEK
            x = series[i : i + 2 * WEEK]
            rows, data, context = sample(w, names, ids, x)
            name = weekfile(w)
            pin = {
                "week": w,
                "rows": len(rows["tick"]),
                "source": archive.source_sha256,
            }
            for k, v in (
                ("panel", rows),
                ("support", data),
                ("context", context),
                ("mark", {"ids": ids, "marks": x[WEEK:, :, 3], "week": w}),
            ):
                dest = out / k / name
                safe_npz(dest, **v)
                pin[k] = digest(dest)
            np.testing.assert_array_equal(mark_data(out, w)["marks"], x[WEEK:, :, 3])
            paths[w].parent.mkdir(parents=True, exist_ok=True)
            write(paths[w], pin)
            result[name] = pin
            print("transferred", w, pin["rows"], flush=True)
            del x, rows, data, context, v
        del series
    write(out / "manifest.json", result)


def verified_marks(folder: Path, w: int):
    """Require the transfer price fingerprint in addition to the shape checks."""
    if w in DAYS:
        manifest = json.loads((folder / "manifest.json").read_bytes())
        file = folder / "mark" / weekfile(w)
        if digest(file) != manifest[file.name]["mark"]:
            raise ValueError("changed transfer quotes")
    return mark_data(folder, w)


def fetch(folder, pins, w, kind):
    file = folder / kind / weekfile(w)
    if w not in DAYS or digest(file) != pins[file.name][kind]:
        raise ValueError("unexpected historical transfer")
    data = read_npz(file)
    if int(data["week"]) != w:
        raise ValueError("mismatched week")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("prepare", "overlap"))
    args = p.parse_args()
    (overlap if args.mode == "overlap" else prepare_series)(args.root)

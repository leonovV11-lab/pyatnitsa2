"""One paired clock extension: 30 instead of 5 cross-sections weekly.

python research_launch_clock.py ROOT --series standard
python research_launch_clock.py ROOT --series transfer

Only historical public files are read. Rebuild only missing weeks. Each midnight
subsample, feature and normalized payoff must match the previous experiment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_capacity_fit import checked
from research_launch_cash_fit import location
from research_launch_horizon import DAY, TICKS, slices
from research_launch_horizon_model import digest, get
from research_launch_learn import context_hash, read_context
from research_launch_panel import STEP, WEEK, read_npz, safe_npz, weekfile
from research_launch_tail import write
from research_launch_transfer import ACTIVE, fetch, interval, sample, verified_marks

CLOCK = tuple(range(0, 5 * DAY, STEP))
PARTS = ("panel", "support", "context")


def prove(whole, midnight):
    """Compare every occurrence. A missing, extra or reordered observation is fatal."""
    x, d, c = whole
    a, b, g = midnight
    ids = np.isin(x["tick"], TICKS)
    if not np.isin(x["tick"], CLOCK).all() or len(
        set(zip(x["tick"], x["asset"], strict=True))
    ) != len(x["tick"]):
        raise ValueError("unregistered clock or duplicate")
    np.testing.assert_array_equal(x["names"], a["names"])
    for k in (
        "tick",
        "asset",
        "reference",
        "turnover",
        "features",
        "momentum",
        "background",
        "early",
    ):
        np.testing.assert_allclose(x[k][ids], a[k], atol=1e-12, rtol=1e-12)
    for k in b:
        if k not in ("keys", "week"):
            np.testing.assert_allclose(d[k][ids], b[k], rtol=1e-12, atol=1e-12)
    times = np.array(TICKS) // STEP
    np.testing.assert_allclose(
        c["spot"][times], g["spot"][times], atol=1e-12, rtol=1e-12, equal_nan=True
    )
    return int(ids.sum())


def anchor(root, w):
    if w in ACTIVE:
        src = root / "holdout13" / "study"
        pins = json.loads((src / "manifest.json").read_bytes())
        return tuple(fetch(src, pins, w, k) for k in PARTS)
    folder = root / "horizon12" / "panel"
    support = root / "capacity13" / "panel"
    m = "manifest_-16_103.json"
    z = root / "context8" if w < 100 else root / "extra8" / "context"
    return (
        get(folder, w, json.loads((folder / m).read_bytes())),
        checked(support, w, json.loads((support / m).read_bytes())),
        read_context(z, w, context_hash(z)[1]),
    )


def store(folder, w, data, midnight):
    key = weekfile(w)
    receipt = {
        "week": w,
        "rows": len(data[0]["tick"]),
        "midnight": prove(data, midnight),
    }
    for k, obj in zip(PARTS, data, strict=True):
        p = folder / k / key
        safe_npz(p, **obj)
        receipt[k] = digest(p)
    (folder / "proof").mkdir(parents=True, exist_ok=True)
    write(folder / "proof" / key.replace(".npz", ".json"), receipt)
    return receipt


def read(folder, w, pin):
    values = []
    for k in PARTS:
        f = folder / k / weekfile(w)
        if pin["week"] != w or digest(f) != pin[k]:
            raise ValueError("changed clock panel")
        data = read_npz(f)
        if int(data["week"]) != w:
            raise ValueError("misdated clock panel")
        values.append(data)
    if len(values[0]["tick"]) != pin["rows"]:
        raise ValueError("missing candidates")
    return tuple(values)


def check_prices(ids, values, marks):
    # Some original quote panels covered an extra day. A new symbol from the
    # next month's catalog may occur there, but must have no quote this week.
    if not np.all(np.diff(ids) > 0) or not np.all(np.diff(marks["ids"]) > 0):
        raise ValueError("unordered or duplicate price ids")
    inner, left, right = np.intersect1d(
        ids, marks["ids"], assume_unique=True, return_indices=True
    )
    if (
        len(inner) == 0
        or not np.isnan(values[:, ~np.isin(ids, inner)]).all()
        or not np.isnan(marks["marks"][:, ~np.isin(marks["ids"], inner)]).all()
    ):
        raise ValueError("changed or missing historical prices")
    np.testing.assert_array_equal(values[:, left], marks["marks"][:, right])


def where(root, w):
    return root / "holdout13" / "study" if w in ACTIVE else location(root, w)


def transfer(root, first):
    from research_launch_holdout_data import Archive

    archive = Archive(root)
    for a in range(first, ACTIVE.stop, 3):
        n = min(3, ACTIVE.stop - a)
        names, ids, series = interval(archive, a, n)
        for j in range(n):
            yield a + j, names, ids, series[j * WEEK : (j + 2) * WEEK]
        del series


def build(root: Path, series):
    earlier = series == "transfer"
    span = ACTIVE if earlier else range(103)
    out = root / "clock15" / "panel"
    (out / "proof").mkdir(parents=True, exist_ok=True)
    pins = {}
    for w in span:
        f = out / "proof" / weekfile(w).replace(".npz", ".json")
        if f.exists():
            pin = json.loads(f.read_bytes())
            data = read(out, w, pin)
            if prove(data, anchor(root, w)) != pin["midnight"]:
                raise ValueError("midnight subsample changed")
            pins[weekfile(w)] = pin
    first = next((w for w in span if weekfile(w) not in pins), None)
    if first is not None:
        tapes = transfer(root, first) if earlier else slices(root, first, span.stop)
        for w, names, ids, bars in tapes:
            if weekfile(w) in pins:
                continue
            marks = verified_marks(where(root, w), w)
            check_prices(ids, bars[WEEK:, :, 3], marks)
            data = sample(w, names, ids, bars, clock=CLOCK)
            pin = store(out, w, data, anchor(root, w))
            pins[weekfile(w)] = pin
            print("matched", w, pin["midnight"], "of", pin["rows"], flush=True)
            del bars, data
    if set(pins) != {weekfile(w) for w in span}:
        raise ValueError("incomplete clock extension")
    write(out / (series + ".json"), pins)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--series", required=True, choices=("standard", "transfer"))
    args = p.parse_args()
    build(args.root, args.series)

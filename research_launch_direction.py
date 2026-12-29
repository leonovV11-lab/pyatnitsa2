"""Supplemental, post-protocol 24h price ranges. No connection to ranking.

python research_launch_direction.py ROOT --series standard
python research_launch_direction.py ROOT --series transfer
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from research_launch_capacity_study import SPANS
from research_launch_cash_fit import location
from research_launch_horizon import TICKS
from research_launch_horizon_model import get, window
from research_launch_panel import COLUMNS, stamp
from research_launch_study import compressed
from research_launch_tail import write
from research_launch_transfer import ACTIVE, DAYS, fetch, verified_marks


def guard(w, provided):
    if provided != set(window(w)):
        raise ValueError("wrong history or missing embargo")
    return list(window(w))


def change(ticks, ids, reference, d, *, clock=TICKS):
    pos = np.searchsorted(d["ids"], ids)
    np.testing.assert_array_equal(d["ids"][pos], ids)
    y = np.full(len(ticks), np.nan)
    for t in np.unique(ticks):
        if t not in clock:
            raise ValueError("unexpected time")
        sel = ticks == t
        quotes = d["marks"][t : t + 288, pos[sel]]
        if len(quotes) != 288:
            raise ValueError("insufficient subsequent prices")
        valid = (np.isfinite(quotes) & (quotes > 0)).all(0)
        y[sel] = np.where(valid, quotes[-1] / reference[sel] - 1.0, np.nan)
    return y


def price(vol, momentum, y, new_vol, new_momentum):
    """Historical quartiles of volatility crossed with the sign of the four-hour move."""
    valid = np.isfinite(y)
    if not valid.any() or not np.isfinite(vol).all() or not np.isfinite(momentum).all():
        raise ValueError("no usable prior observations")
    edges = np.quantile(vol, [0.25, 0.5, 0.75])
    old = 2 * np.searchsorted(edges, vol) + (momentum > 0)
    current = 2 * np.searchsorted(edges, new_vol) + (new_momentum > 0)
    result = np.empty((len(new_vol), 5))
    for k in np.unique(current):
        ix = valid & (old == k)
        empirical = y[ix] if ix.sum() >= 50 else y[valid]
        result[current == k] = [
            *np.quantile(empirical, [0.10, 0.50, 0.90]),
            np.mean(empirical > 0),
            len(empirical),
        ]
    return result


def calculate(root: Path, series, version=14):
    from research_launch_clock import CLOCK, read
    from research_launch_panel import weekfile
    from research_launch_selection_history import HISTORY, HOURS, price_marks, source

    isolated = series == "H"
    if isolated != (version == 16):
        raise ValueError("H uses V16, standard B and C share the V15 direction records")
    dense = version in (15, 16)
    clock = CLOCK if dense else TICKS
    destination = root / {14: "payoff14", 15: "clock15", 16: "selection16"}[version]
    extension = root / "clock15" / "panel"
    extra = (
        json.loads((extension / (series + ".json")).read_bytes())
        if version == 15
        else {}
    )
    earlier = series == "transfer"
    spans = [(ACTIVE.start, ACTIVE.stop)] if earlier else SPANS
    folder = root / ("holdout13/study" if earlier else "horizon12/panel")
    sequence = DAYS if earlier else range(-16, 103)
    if isolated:
        spans = [(-105, -93)]
        sequence = HISTORY
        folder = destination / "archive"
    manifest = folder / (
        "manifest.json" if earlier or isolated else "manifest_-16_103.json"
    )
    pins = json.loads(manifest.read_bytes())
    saved = {}
    with ExitStack() as stack:
        dest = {}
        audit = {}
        for a, b in spans:
            out = destination / f"result_{a}"
            out.mkdir(parents=True, exist_ok=True)
            dest[a] = stack.enter_context(compressed(out / "direction.csv.gz"))
            dest[a].writerow(
                [
                    "time_msk",
                    "asset",
                    "price",
                    "return_q10",
                    "return_q50",
                    "return_q90",
                    "p_up",
                    "prior_n",
                    "change24",
                ]
            )
            audit[a] = []
        for w in sequence:
            if isolated:
                rows = source(
                    folder, w, pins[weekfile(w)], "dense" if w in HOURS else "midnight"
                )[0]
            else:
                rows = (
                    fetch(folder, pins, w, "panel") if earlier else get(folder, w, pins)
                )
            if version == 15 and (w in ACTIVE if earlier else w >= 0):
                rows = read(extension, w, extra[f"week_{w}.npz"])[0]
            vol = rows["features"][:, COLUMNS.index("vol24h")]
            momentum = rows["features"][:, COLUMNS.index("r4h")]
            a = next((a for a, b in spans if a <= w < b), None)
            pred = None
            if a is not None:
                periods = guard(w, {u for u in saved if u < w - 1})
                past = [
                    np.concatenate([saved[u][k] for u in periods]) for k in range(3)
                ]
                pred = price(past[0], past[1], past[2], vol, momentum)
            # Open this week's 24h labels only after the estimates exist.
            if isolated and w not in HOURS:
                saved[w] = (vol, momentum, rows["change24"])
                continue
            quotes = (
                price_marks(folder, w, pins[weekfile(w)])
                if isolated
                else verified_marks(folder if earlier else location(root, w), w)
            )
            outcome = change(
                rows["tick"],
                rows["asset"],
                rows["reference"],
                quotes,
                clock=clock,
            )
            if isolated or earlier or (dense and w >= 0):
                np.testing.assert_allclose(
                    outcome, rows["change24"], equal_nan=True, atol=1e-12, rtol=1e-12
                )
            midnight = np.isin(rows["tick"], TICKS)
            saved[w] = (vol[midnight], momentum[midnight], outcome[midnight])
            saved.pop(w - 27, None)
            if a is None or pred is None:
                continue
            valid = np.isfinite(outcome)
            audit[a].append(np.column_stack((pred[valid], outcome[valid])))
            dates = {i: stamp(w, i) for i in clock}
            for j, t in enumerate(rows["tick"]):
                dest[a].writerow(
                    [
                        dates[int(t)],
                        rows["names"][rows["asset"][j]],
                        rows["reference"][j],
                        *pred[j, :4],
                        int(pred[j, 4]),
                        outcome[j] if valid[j] else "",
                    ]
                )
    for a, res in audit.items():
        q = np.concatenate(res)
        y = q[:, 5]
        write(
            destination / f"result_{a}" / "direction.json",
            {
                "supplement_only": True,
                "scored": len(q),
                "positive": float(np.mean(y > 0)),
                "expected": float(q[:, 3].mean()),
                "brier": float(np.mean((q[:, 3] - (y > 0)) ** 2)),
                "coverage": float(((q[:, 0] <= y) & (q[:, 2] >= y)).mean()),
                "mean_width": float(np.mean(q[:, 2] - q[:, 0])),
            },
        )
        print("24h", a, len(q), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=("standard", "transfer", "H"), required=True)
    cli.add_argument("--version", type=int, choices=(14, 15, 16), default=14)
    args = cli.parse_args()
    calculate(args.root, args.series, args.version)

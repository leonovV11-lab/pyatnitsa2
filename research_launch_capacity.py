"""Precommitted five-minute participation limits, V13. Offline labels only.

python research_launch_capacity.py ROOT --first -16 --stop 103
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_horizon import CUT, TICKS, slices
from research_launch_horizon_model import digest, get
from research_launch_model import groups, identity
from research_launch_panel import WEEK, safe_npz, weekfile
from research_launch_paths import (
    BUY,
    EPS,
    GAP,
    INACTIVE,
    LIMIT,
    OUTSIDE,
    SELL,
    STOP,
    TAKE,
    TRAIL,
    _first,
)
from research_launch_tail import write

SHARE = 0.01
SUPPORT = (
    "entry_price",
    "entry_cap",
    "due",
    "sale_price",
    "sale_cap",
    "why",
    "last_close",
    "net",
    "unfilled",
)


def flow(history):
    if history.ndim != 3 or history.shape[0] != 12 or history.shape[2] != 9:
        raise ValueError("exactly one closed hour required")
    q = history[:, :, 5]
    amount = q.sum(0)
    if not np.isfinite(q).all() or np.any(q < 0) or np.any(amount <= 0):
        raise ValueError("invalid turnover")
    share = q / amount
    return np.column_stack(
        (
            (share**2).sum(0),
            share[-1],
            (history[:, :, 6] > 0).mean(0),
            np.median(q, 0) / q.mean(0),
        )
    )


def active(a):
    v = a[..., [0, 3, 4, 5, 6]]
    return (np.isfinite(v) & (v > 0)).all(-1)


def execution(a, eligible):
    trade = active(a) & eligible
    p = np.divide(a[..., 5], a[..., 4], out=np.zeros_like(a[..., 5]), where=trade)
    return p, np.where(trade, a[..., 4] * SHARE, 0.0)


def paths(a, ref, budget, *, daily=False, clock=TICKS, capture=False):
    """Only fills consume the volume in their bar. No such volume is a predictor."""
    end = 289 if daily else len(a) - 9
    if (
        (capture and daily)
        or ref.ndim != 1
        or budget.shape != ref.shape
        or a.shape != ((300 if daily else end + 9), len(ref), 9)
        or clock not in (TICKS, tuple(range(0, 1440, 48)))
        or (not daily and CUT - end not in clock)
        or not np.all(np.isfinite(ref) & (ref > 0) & np.isfinite(budget) & (budget > 0))
    ):
        raise ValueError("invalid path length or budget")
    seen = active(a[0])
    close_enough = seen & (np.abs(a[0, :, 3] / ref - 1) <= 0.005 + EPS)
    entry, cap = execution(a[1], close_enough)
    bought = cap > 0
    p = np.where(bought, entry, ref)
    qty = np.minimum(budget / (p * BUY), cap)
    close = a[1:end, :, 3]
    gap = ~np.isfinite(close) | (close <= 0)
    stopped = close <= p * (0.975 + EPS)
    trail = np.zeros_like(stopped)
    if daily:
        best = np.maximum.accumulate(np.where(gap, 0.0, close), axis=0)
        trail = (best >= p * (1.03 - EPS)) & (close <= best * (0.9875 + EPS))
    # V17. Observe the close, never the intrabar high. A trigger in bar i
    # schedules the first sale in i+2, including a full bar after notification.
    take = close >= p * (1.04 - EPS) if capture else np.zeros_like(stopped)
    event = np.minimum(len(close) - 1, _first(gap | stopped | trail | take))
    j = np.arange(len(ref))
    why = np.select(
        [gap[event, j], stopped[event, j], trail[event, j], take[event, j]],
        [GAP, STOP, TRAIL, TAKE],
        default=LIMIT,
    )
    why = np.where(bought, why, np.where(seen & ~close_enough, OUTSIDE, INACTIVE))
    due = np.where(bought, event + 3, 0)
    ix = due[:, None] + np.arange(6)
    sale_price, sale_cap = execution(a[ix, j[:, None]], bought[:, None])
    remaining = qty.copy()
    received = np.zeros_like(qty)
    for k in range(6):
        piece = np.minimum(remaining, sale_cap[:, k])
        remaining -= piece
        received += piece * sale_price[:, k] * SELL
    quotes = a[: end + 8, :, 3]
    i = np.arange(len(quotes))[:, None]
    last = np.max(
        np.where((i < due + 6) & np.isfinite(quotes) & (quotes > 0), i, -1), axis=0
    )
    marked = np.where(last >= 0, quotes[last, j], 0.0)
    return {
        "entry_price": entry,
        "entry_cap": cap,
        "due": due,
        "sale_price": sale_price,
        "sale_cap": sale_cap,
        "why": why,
        "last_close": marked,
        "unfilled": remaining,
        "net": (received - qty * entry * BUY) / budget,
    }


def prepare(rows, ids, x, *, clock=TICKS, capture=False):
    pieces = []
    for part in groups(rows["tick"]):
        t = int(rows["tick"][part.start])
        if t not in clock:
            raise ValueError("unexpected decision")
        cols = np.searchsorted(ids, rows["asset"][part])
        np.testing.assert_array_equal(ids[cols], rows["asset"][part])
        closed = x[WEEK + t - 12 : WEEK + t, cols]
        ref = rows["reference"][part]
        np.testing.assert_array_equal(closed[-1, :, 3], ref)
        h = closed[:, :, 5].sum(0)
        np.testing.assert_allclose(h, rows["turnover"][part], rtol=1e-12, atol=1e-8)
        amount = np.minimum(100.0, 0.001 * h)
        micro = flow(closed)
        future = x[WEEK + t : WEEK + CUT + 9, cols]
        trial = paths(future, ref, amount, clock=clock, capture=capture)
        pieces.append({"flow": micro, "budget": amount, **trial})
    data = {k: np.concatenate([a[k] for a in pieces]) for k in pieces[0]}
    return {**data, "keys": identity(rows), "week": rows["week"]}


def build(root: Path, first, stop):
    if not -16 <= first < stop <= 103:
        raise ValueError("unsupported interval")
    h = root / "horizon12" / "panel"
    pins = json.loads((h / "manifest_-16_103.json").read_bytes())
    out = root / "capacity13" / "panel"
    result = {}
    for w, names, ids, x in slices(root, first, stop):
        rows = get(h, w, pins)
        np.testing.assert_array_equal(rows["names"], names)
        data = prepare(rows, ids, x)
        name = weekfile(w)
        safe_npz(out / name, **data)
        result[name] = {"sha256": digest(out / name), "rows": len(data["net"])}
        print("labels", w, len(data["net"]), flush=True)
        del x
    write(out / f"manifest_{first}_{stop}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    args = parser.parse_args()
    build(args.root, args.first, args.stop)

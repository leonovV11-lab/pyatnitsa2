"""Ex-post signal diagnostics. Counterfactuals never create trading advice."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_universe_cash import EVENT, MINIMUM, UNIT, acquire, dispose, traded
from research_launch_universe_features import DAY, HOUR

LEVELS = (10, 20, 40)
EARLY = EVENT["early"]


def single(x, j, ref, budget):
    """One isolated signal through the daily close, plus a prefix bound.

    The first sale request time is independent of order size. Given an
    entry, any smaller purchase can consume at most a prefix of these sales.
    """
    empty = {"reason": "", "spent": 0.0, "proceeds": 0.0, "pnl": 0.0, "upper": 0.0}
    if j >= DAY - HOUR:
        return {**empty, "status": "closing"}
    if budget < MINIMUM:
        return {**empty, "status": "reserve"}
    b = acquire(EARLY, ref, budget, x[j], x[j + 1])
    if b.status != "bought":
        return {**empty, "status": b.status}
    peak = float(x[j + 1, 3])
    trigger = 0
    reason = ""
    left = b.steps
    margin = []
    sells = []
    for k in range(j + 1, DAY):
        row = x[k]
        if not trigger:
            end = k + 1
            live = traded(row)
            if live:
                peak = max(peak, float(row[3]))
            if end >= DAY - HOUR:
                reason = "end"
            elif end >= j + EARLY.lifetime:
                reason = "time"
            elif live and row[3] <= 0.97 * b.price:
                reason = "stop"
            elif live and row[3] <= 0.95 * peak:
                reason = "trail"
            if reason:
                trigger = end
        if trigger and k >= trigger + EARLY.lag:
            sale = dispose(EARLY, left, row)
            if sale.steps:
                left -= sale.steps
                sells.append(sale.cash)
                margin.append(max(0.0, sale.cash - b.price * sale.steps / UNIT))
                if left == 0:
                    break
    proceeds = math.fsum(sells)
    positive = math.fsum(margin)
    return {
        "status": "bought",
        "spent": -b.cash,
        "proceeds": proceeds,
        "pnl": proceeds + b.cash,
        "reason": reason,
        "upper": positive + 1e-8 * (1 + positive),
    }


def isolated(x, j, ref, hour):
    require(
        x.shape == (DAY, 6) and 0 <= j < DAY and hour > 0 and ref > 0, "invalid session"
    )
    maximum = hour * EARLY.cap
    high = single(x, j, ref, maximum)
    small = high.copy() if maximum <= 250 else single(x, j, ref, 250.0)
    small["upper"] = high["upper"]
    require(small["pnl"] <= high["upper"] + 1e-8, "inconsistent individual bound")
    return small


def moves(t, names, x, times):
    require(
        t % DAY == 0 and x.shape == (DAY, len(names), 6) and len(times) == 3,
        "wrong UTC calendar",
    )
    date = datetime.fromtimestamp(t * 300, UTC).date().isoformat()
    live = x[:, :, 4] > 0
    eligible = np.isfinite(x[:, :, 3]).all(axis=0) & live.any(axis=0)
    first = live.argmax(axis=0)
    base = x[first, np.arange(len(names)), 0]
    for level in LEVELS:
        reached = live & (x[:, :, 3] >= base * (1 + level / 100))
        crossing = reached.argmax(axis=0)
        for raw in np.flatnonzero(eligible & reached.any(axis=0)):
            i = int(raw)
            j = int(crossing[i])
            end = t + j + 1
            earlier = [a[i] if i in a and t <= a[i] < end else -1 for a in times]
            yield {
                "date": date,
                "symbol": names[i],
                "level": level,
                "first": t + int(first[i]),
                "base": float(base[i]),
                "tick": end,
                "price": float(x[j, i, 3]),
                "alert": earlier[0],
                "year": earlier[1],
                "reset": earlier[2],
            }


def week_ci(returns):
    """Circular moving-block bootstrap of the arithmetic mean. Block size 7.

    Retain the last incomplete week and sample contiguous 7-day blocks.
    This describes sampling dispersion, not selection or regime uncertainty.
    """
    v = np.asarray(returns, dtype=np.float64)
    n = len(v)
    require(n >= 7 and np.isfinite(v).all(), "too few days")
    rng = np.random.default_rng(20261231)
    starts = rng.integers(n, size=(10000, (n + 6) // 7))
    weekly = np.lib.stride_tricks.sliding_window_view(np.r_[v, v[:6]], 7)
    sums = weekly.sum(axis=1)
    total = sums[starts[:, :-1]].sum(axis=1)
    total += weekly[starts[:, -1], : ((n - 1) % 7 + 1)].sum(axis=1)
    return [float(z) for z in np.quantile(total / n, [0.025, 0.975])]

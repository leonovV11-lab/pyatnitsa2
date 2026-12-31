"""Past-only empirical interval and execution forecasts for V26.

Each refit uses 504 hourly decision times. Outcomes of a decision end after
25 hours. A failed entry is zero for a reservation and absent in conditional
win probability. The direction target is the 24-hour closing price.
"""

from __future__ import annotations

import math

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_universe_cash import BASE, acquire, dispose
from research_launch_universe_features import AFTER, DAY, HOUR

HISTORY = 21 * DAY
DELTA = HISTORY + AFTER - HOUR
TARGETS = ("change", "fill", "net")
CALIBRATE = ("tick", "group", *TARGETS)
OUTPUTS = ("p_up", "low", "median", "high", "p_fill", "p_win", "expected")


def join(items):
    if not items or any(set(x) != set(items[0]) for x in items):
        raise ValueError("inconsistent panel fields")
    return {k: np.concatenate([x[k] for x in items]) for k in items[0]}


def lesson(x, a):
    ids = x["asset"]
    n = len(ids)
    out = {k: np.full(n, np.nan) for k in TARGETS}
    if a is None or len(a) < DAY:
        return out
    close = a[DAY - 1, ids, 3]
    observed = np.isfinite(close) & (close > 0)
    out["change"][observed] = close[observed] / x["price"][observed] - 1.0
    if len(a) < AFTER:
        return out
    require(len(a) == AFTER, "wrong outcome horizon")
    for j, i in enumerate(ids):
        amount = min(100.0, float(x["limit"][j]))
        f = acquire(BASE, float(x["price"][j]), amount, a[0, i], a[1, i])
        net = f.cash
        left = f.steps
        out["fill"][j] = int(left > 0)
        if left:
            for row in a[DAY + 1 :, i]:
                s = dispose(BASE, left, row)
                net += s.cash
                left -= s.steps
                if not left:
                    break
        # Any unliquidated remainder at 25h is worth zero for this label.
        out["net"][j] = net / amount
    return out


def admit(group, history, expected):
    return bool(
        group == 31 and history >= 24 and math.isfinite(expected) and expected > 0
    )


def project(z, start, stop):
    t = z["tick"]
    groups = z["group"]
    require(
        start % HOUR == stop % HOUR == 0
        and start < stop
        and all(len(z[k]) == len(t) for k in CALIBRATE)
        and np.all(np.diff(t) >= 0)
        and np.all(t % HOUR == 0)
        and np.all(((groups >= 0) & (groups < 16)) | (groups == 31)),
        "unaligned forecast population",
    )
    begin, end = np.searchsorted(t, [start, stop])
    out = {k: np.full(end - begin, np.nan) for k in OUTPUTS}
    for k in ("history", "paid", "known"):
        out[k] = np.zeros(end - begin, np.int32)
    for group in np.unique(groups[begin:end]):
        index = np.flatnonzero(groups == group)
        ticks = t[index]
        changed = z["change"][index]
        fills = z["fill"][index]
        net = z["net"][index]
        times = np.unique(ticks[(ticks >= start) & (ticks < stop)])
        cuts = np.searchsorted(
            ticks, np.stack([times - DELTA, times - AFTER + HOUR, times, times + HOUR])
        )
        for left, right, a, b in cuts.T:
            if left == right:
                continue
            s = index[a:b] - begin
            r = changed[left:right]
            r = r[np.isfinite(r)]
            if len(r):
                out["known"][s] = len(r)
                out["p_up"][s] = (r > 0).mean()
                lo, mid, hi = np.quantile(r, [0.1, 0.5, 0.9])
                out["low"][s] = lo
                out["median"][s] = mid
                out["high"][s] = hi
            y = net[left:right]
            f = fills[left:right]
            require(
                np.isfinite(y).all()
                and ((f == 0) | (f == 1)).all()
                and (y[f == 0] == 0).all()
                and y.min() >= -1.000000001,
                "unsettled history",
            )
            paid = y[f == 1]
            out["history"][s] = len(y)
            out["paid"][s] = len(paid)
            out["expected"][s] = y.mean()
            out["p_fill"][s] = len(paid) / len(y)
            if len(paid):
                out["p_win"][s] = (paid > 0).mean()
    return out

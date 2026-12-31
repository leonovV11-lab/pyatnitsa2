"""Counterfactual target after all simulated costs on an isolated 250 USDT reserve.

The features module does not call this code. A label exists only once its
entire seven-hour window is in the same temporal partition as its signal.
"""

from __future__ import annotations

import math

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_universe_cash import EVENT, acquire, dispose, threshold

TERMS = EVENT["guard"]
HORIZON = 84
RESERVE = 250.0
TARGET = {
    "reason": "U8",
    "net": "f8",
    "spent": "f8",
    "proceeds": "f8",
    "fill": "i1",
    "final": "i8",
}


def exit_signal(path: np.ndarray, price: float, exact=False):
    # At t+2 the purchase is confirmed. The t+72 time exit has priority.
    z = path[1 : TERMS.lifetime - 1]
    live = z[:, 4] > 0
    px = z[:, 3]
    peak = np.maximum.accumulate(np.where(live, px, -np.inf))
    lower = px <= 0.97 * price
    trail = px <= 0.95 * peak
    if exact:
        # Numerical comparisons far from equality agree. Use integer percent
        # comparisons on the decimal representations in the rounding band.
        for j in np.flatnonzero(
            live & (np.abs(px - 0.97 * price) <= 8 * math.ulp(0.97 * price))
        ):
            lower[j] = threshold(px[j], price, 97, True)
        line = 0.95 * peak
        for j in np.flatnonzero(live & (np.abs(px - line) <= 8 * np.spacing(line))):
            trail[j] = threshold(px[j], peak[j], 95, True)
    hit = np.flatnonzero(live & (lower | trail))
    if not len(hit):
        return TERMS.lifetime, "time"
    j = int(hit[0])
    return j + 2, "stop" if lower[j] else "trail"


def single(t: int, price: float, hour: float, path: np.ndarray, exact=False):
    require(path.shape == (HORIZON, 6), "incomplete label window")
    reserve = min(RESERVE, hour * TERMS.cap)
    buy = acquire(TERMS, price, reserve, path[0], path[1])
    if buy.status != "bought":
        return {
            "reason": buy.status,
            "fill": 0,
            "spent": 0.0,
            "proceeds": 0.0,
            "net": 0.0,
            "final": 0,
        }
    trigger, code = exit_signal(path, buy.price, exact)
    left = buy.steps
    final = t + HORIZON
    proceeds = []
    for j in range(trigger + TERMS.lag, HORIZON):
        sale = dispose(TERMS, left, path[j])
        if sale.steps:
            proceeds.append(sale.cash)
            left -= sale.steps
            if not left:
                final = t + j + 1
                break
    cash = math.fsum(proceeds)
    return {
        "reason": code,
        "fill": 1,
        "spent": -buy.cash,
        "proceeds": cash,
        "net": (cash + buy.cash) / RESERVE,
        "final": final,
    }


def observations(t: int, info, path: np.ndarray, stop: int, exact=False):
    n = len(info["tick"])
    require((info["tick"] == t).all() and t < stop, "crossed signal clock")
    if t + HORIZON > stop:
        return {
            k: np.full(
                n,
                {"reason": "censored", "fill": -1, "final": 0}.get(k, np.nan),
                dtype=dtype,
            )
            for k, dtype in TARGET.items()
        }
    require(len(path) == HORIZON, "missing future observations")
    out = {k: np.empty(n, dtype=dtype) for k, dtype in TARGET.items()}
    for j, i in enumerate(info["asset"]):
        values = single(
            t, float(info["price"][j]), float(info["hour"][j]), path[:, i, :], exact
        )
        for key, x in out.items():
            x[j] = values[key]
    return out

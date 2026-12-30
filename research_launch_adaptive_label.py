"""Reference outcomes for training, strictly twelve hours after observation.

The experiment learns the return on reserved cash, including non-execution.
Closed but incomplete data is kept distinct from the right edge and no fill.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research_launch_adaptive_features import LIFE, TIME_EXIT, View
from research_launch_day_trade import BASE
from research_launch_okx_fills import Grid, dec, purchase, sell


@dataclass(frozen=True)
class Trial:
    net: float
    filled: bool = False
    trigger: int = -1
    last: int = -1
    trailing: bool = False
    left: int = 0


@dataclass(frozen=True)
class Observation:
    q: View
    change: np.ndarray
    net: np.ndarray
    fill: np.ndarray
    trigger: np.ndarray
    last: np.ndarray
    trailing: np.ndarray
    left: np.ndarray
    paid_end: np.ndarray


def stop_touched(last: float, peak: float, distance: float):
    """Avoid a one-ULP false negative on the displayed stop price."""
    threshold = peak * (1.0 - distance)
    if abs(last - threshold) > 1e-14 * peak:
        return last < threshold
    return dec(last) <= dec(peak) * (1 - dec(distance))


def trial(grid: Grid, ref: float, distance: float, budget: float, bars: np.ndarray):
    if bars.shape != (LIFE, 7) or not 0 < distance < 1 or budget <= 0:
        raise ValueError("invalid completed path")
    n = BASE.lag
    entry = purchase(grid, ref, budget, bars[n - 1], bars[n], BASE)
    if not entry.steps:
        return Trial(0.0)
    prices = bars[n:TIME_EXIT, 3]
    available = bars[n:TIME_EXIT, 6] > 0
    peak = np.maximum.accumulate(np.where(available, prices, -np.inf))
    near = np.flatnonzero(available & (prices <= peak * (1 - distance + 1e-14)))
    signal = next(
        (n + int(j) + 1 for j in near if stop_touched(prices[j], peak[j], distance)),
        TIME_EXIT,
    )
    left = entry.steps
    last = -1
    cash = entry.cash
    for m in range(signal + n, LIFE):
        fill = sell(grid, left, bars[m], BASE)
        if fill.steps:
            last = m + 1
            left -= fill.steps
            cash += fill.cash
            if not left:
                break
    # Remaining base units have not produced cash in this label. The
    # portfolio itself retains all unsold inventory and can liquidate later.
    return Trial(cash / budget, True, signal, last, signal < TIME_EXIT, left)


def observe(q: View, grids: tuple[Grid, ...], raw: np.ndarray, now: int):
    if (
        now != q.tick + LIFE
        or raw.shape != (LIFE, len(q.names), 7)
        or len(grids) != len(q.names)
    ):
        raise ValueError("not an exact, completed forecast path")
    n = len(q.ids)
    change, net, fill, paid = (np.full(n, np.nan) for _ in range(4))
    trigger, last = (np.full(n, -1, dtype=np.int16) for _ in range(2))
    left = np.full(n, -1, dtype=np.int64)
    trailing = np.zeros(n, dtype=np.int8)
    quotes = raw[:, q.ids]
    complete = np.isfinite(quotes[:, :, 3]).all(0)
    change[complete] = quotes[-1, complete, 3] / q.price[complete] - 1
    paid[complete] = quotes[-1, complete, 6]
    for j in np.flatnonzero(complete):
        r = trial(
            grids[q.ids[j]],
            q.price[j],
            q.trail[j],
            min(100.0, q.limit[j]),
            quotes[:, j],
        )
        net[j] = r.net
        fill[j] = r.filled
        trigger[j] = r.trigger
        last[j] = r.last
        left[j] = r.left
        trailing[j] = r.trailing
    return Observation(q, change, net, fill, trigger, last, trailing, left, paid)

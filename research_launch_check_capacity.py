"""Independent scalar replay of the V13 participation limits."""

from __future__ import annotations

from math import fsum, inf, isfinite
from statistics import median

import numpy as np

_BUY = 1.0015 * 1.002
_SELL = 0.9985 * 0.998
_EPS = 1e-14
_WEEKLY = tuple(1968 - tick + 9 for tick in range(0, 1153, 288))


def _active(row) -> bool:
    return all(0 < float(row[k]) < inf for k in (0, 3, 4, 5, 6))


def _due(x: np.ndarray, price: float, daily: bool) -> int:
    last = 288 if daily else len(x) - 10
    high = 0.0
    stop = price * (0.975 + _EPS)
    trail = price * (1.03 - _EPS)
    # Stop checking on the first decisive closing print. The bar immediately
    # after that print belongs to the execution delay.
    for i, close in enumerate(memoryview(x[1 : last + 1, 3]), 1):
        if not isfinite(close) or close <= stop:
            return i + 2
        if daily:
            high = max(high, close)
            if high >= trail and close <= high * (0.9875 + _EPS):
                return i + 2
    return last + 2


def attempt(
    x: np.ndarray, ref: float, budget: float, *, daily: bool = False
) -> dict[str, float | int]:
    """Express cash PnL per unit of the whole original reservation."""
    if x.ndim != 2 or x.shape[1] != 9 or len(x) not in ((300,) if daily else _WEEKLY):
        raise ValueError("unexpected five-minute horizon")
    if not 0 < ref < inf or not 0 < budget < inf:
        raise ValueError("expected a positive reference and reservation")
    if (
        not _active(x[0])
        or abs(float(x[0, 3]) / ref - 1) > 0.005 + _EPS
        or not _active(x[1])
    ):
        return {
            "entry_cap": 0.0,
            "entry_price": 0.0,
            "due": 0,
            "net": 0.0,
            "unfilled": 0.0,
        }

    cap = 0.01 * float(x[1, 4])
    price = float(x[1, 5]) / float(x[1, 4])
    remaining = min(cap, budget / (price * _BUY))
    movements = [-remaining * price * _BUY]
    due = _due(x, price, daily)
    for i in range(due, due + 6):
        if remaining <= 0:
            break
        row = x[i]
        if not _active(row):
            continue
        volume = float(row[4])
        part = min(remaining, volume * 0.01)
        movements.append(part * (float(row[5]) / volume) * _SELL)
        remaining -= part
    # Unsold units receive no cash credit. The unspent reserve had no debit.
    return {
        "entry_cap": cap,
        "entry_price": price,
        "due": due,
        "net": fsum(movements) / budget,
        "unfilled": remaining,
    }


def flow(history: np.ndarray, j: int) -> tuple[float, float, float, float]:
    """Concentration and activity in the twelve completed five-minute bars."""
    if (
        history.ndim != 3
        or history.shape[0] != 12
        or history.shape[2] != 9
        or not 0 <= j < history.shape[1]
    ):
        raise ValueError("expected one symbol of an aligned hour")
    volumes = []
    active = 0
    for candle in history[:, j, :]:
        quote = float(candle[5])
        trades = float(candle[6])
        if not 0 <= quote < inf or not 0 <= trades < inf:
            raise ValueError("incomplete or invalid turnover history")
        volumes.append(quote)
        active += trades > 0
    total = fsum(volumes)
    if total <= 0:
        raise ValueError("turnover shares require a positive total")
    return (
        fsum((q / total) ** 2 for q in volumes),
        volumes[-1] / total,
        active / 12,
        median(volumes) / (total / 12),
    )

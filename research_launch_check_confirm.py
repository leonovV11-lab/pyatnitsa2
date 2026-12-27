"""Independent V9 check on the twelve closed bars around a warning."""

from __future__ import annotations

from math import inf, isfinite
from statistics import median

import numpy as np

_EPS = 1e-14


def _share(
    close: list[float], quote: list[float], bought: list[float], start: int
) -> float | None:
    volume = active = 0.0
    for k in range(start, start + 6):
        price, amount, buy = close[k], quote[k], bought[k]
        if not (0.0 < price < inf and 0.0 <= buy <= amount < inf):
            return None
        volume += amount
        active += buy
    return active / volume if volume > 0 else None


def reference(
    closed: np.ndarray, ref: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Measure the whole liquid universe before applying any watch list."""
    if ref.ndim != 1 or closed.shape != (12, ref.size, 9):
        raise ValueError("Expected 12 closed bars for each warning price")
    valid = np.zeros(ref.size, dtype=bool)
    confirmed = np.zeros_like(valid)
    returns: list[float] = []
    candidates: dict[int, float] = {}
    closes, quotes, buys = (closed[:, :, j].T.tolist() for j in (3, 5, 8))
    for i, price in enumerate(ref.tolist()):
        if not isfinite(price) or price <= 0:
            raise ValueError("Liquid pairs require positive finite warning prices")
        close, quote, bought = closes[i], quotes[i], buys[i]
        current = _share(close, quote, bought, 6)
        if current is None:
            continue
        valid[i] = True
        change = close[-1] / price - 1
        returns.append(change)
        if change <= _EPS or current <= 0.5 + _EPS:
            continue
        previous = _share(close, quote, bought, 0)
        if previous is None or current <= previous + _EPS:
            continue
        for value in close[6:]:
            move = value / price - 1
            if move <= -0.025 + _EPS or move >= 0.01 - _EPS:
                break
        else:
            candidates[i] = change

    if len(returns) < 30:
        return valid, confirmed, np.nan
    center = median(returns)
    for i, change in candidates.items():
        confirmed[i] = change > center + _EPS
    return valid, confirmed, center


def choose(
    names: tuple[str, ...],
    eligible: np.ndarray,
    probability: np.ndarray,
    valid: np.ndarray,
    confirmed: np.ndarray,
) -> dict[str, list[int]]:
    """Freeze the original ranking before applying the delayed observations."""
    if any(a.shape != (len(names),) for a in (eligible, probability, valid, confirmed)):
        raise ValueError("Each selection field must align with the names")
    ranked = [i for i in range(len(names)) if eligible[i]]
    if any(not isfinite(probability[i]) for i in ranked):
        raise ValueError("Eligible pairs require finite predictions")
    ranked.sort(key=lambda i: (-float(probability[i]), names[i]))
    watch = ranked[: (len(ranked) + 9) // 10]
    immediate = watch[:2]
    return {
        "watch": watch,
        "immediate": immediate,
        "delay": [i for i in immediate if valid[i]],
        "confirm": [i for i in watch if confirmed[i]][:2],
    }

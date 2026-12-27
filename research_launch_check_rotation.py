"""Independent scalar V7 selection and simulation, with no market data access."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from math import isfinite

import numpy as np

from research_launch_check_paths import (
    _EPS,
    _GAP,
    _INACTIVE,
    _OUTSIDE,
    _STOP,
    _TIME,
    _TRAIL,
    _WRITEOFF,
    _opening,
    _warning,
    reference,
)

_R4, _R24, _VOL, _GAP_TO_HIGH = 2, 3, 4, 6


def _positive_peers(ordered: list[float], own: float) -> bool:
    """Median after removing one occurrence of own, with no per-row copying."""
    n = len(ordered) - 1
    left, right = (n - 1) // 2, n // 2
    removed = bisect_left(ordered, own)
    return ordered[left + (removed <= left)] + ordered[right + (removed <= right)] > 0


def _scores(factors: dict[int, tuple[float, ...]]) -> dict[int, int]:
    columns = [sorted(col) for col in zip(*factors.values())]
    scores = {}
    for i, row in factors.items():
        if row[0] <= 0 or row[1] <= 0:
            continue
        # Twice each one-based midrank is integral. Its percentile is the
        # result divided by 2N, so the inclusive half-rank cutoff is N.
        ranks = [
            bisect_left(col, value) + 1 + bisect_right(col, value)
            for col, value in zip(columns, row, strict=True)
        ]
        if min(ranks) >= len(factors):
            scores[i] = sum(ranks)
    return scores


def decision(
    features: np.ndarray,
    eligible: np.ndarray,
    asset: np.ndarray,
    names: tuple[str, ...],
    history: dict[int, np.ndarray],
) -> dict[str, int | list[int]]:
    """Return local leaders and the market-qualified control pool in input order."""
    n = len(features)
    if (
        features.shape != (n, 35)
        or eligible.shape != (n,)
        or asset.shape != (n,)
        or any(k not in history or history[k].shape != (n,) for k in (0, 24, 72, 144))
        or any(not 0 <= k < len(names) for k in asset)
    ):
        raise ValueError("Misaligned rotation snapshot")
    symbols = [names[int(k)] for k in asset]
    result: dict[str, int | list[int]] = {"full": -1, "unfiltered": -1, "pool": []}
    factors = {}
    for i in range(n):
        if not eligible[i]:
            continue
        vol = float(features[i, _VOL])
        gap = float(features[i, _GAP_TO_HIGH])
        if not isfinite(vol) or vol < 0.001 or not isfinite(gap):
            continue
        prices = [float(history[k][i]) for k in (24, 72, 144)]
        if all(isfinite(p) and p > 0 for p in prices):
            p24, p72, p144 = prices
            factors[i] = (p24 / p72 - 1, p24 / p144 - 1, gap, -vol)
    if len(factors) < 20:
        return result
    score = _scores(factors)
    if not score:
        return result
    leaders = sorted(score, key=lambda i: (-score[i], symbols[i]))
    result["unfiltered"] = leaders[0]
    if n < 30 or "BTCUSDT" not in symbols:
        return result
    btc = symbols.index("BTCUSDT")
    current, past = float(history[0][btc]), float(history[144][btc])
    if not (isfinite(current) and isfinite(past) and current > past > 0):
        return result
    four, day = features[:, _R4].tolist(), features[:, _R24].tolist()
    sorted_four, sorted_day = sorted(four), sorted(day)
    pool = [
        i
        for i in factors
        if _positive_peers(sorted_four, four[i]) and _positive_peers(sorted_day, day[i])
    ]
    allowed = set(pool)
    for i in leaders:
        if i in allowed:
            result.update(full=i, pool=pool)
            break
    return result


def attempt(
    x: np.ndarray, ref: float, lag: int, short: bool = False
) -> dict[str, float | int | bool]:
    """Use the original one-day warning and either a one- or three-day exit."""
    if short:
        return reference(x, ref, lag)
    if x.ndim != 2 or x.shape[1] != 9 or len(x) < 876:
        raise ValueError("Expected a 73-hour candle window for one asset")
    if lag not in (1, 3) or not isfinite(ref) or ref <= 0:
        raise ValueError("Invalid lag or reference")
    closes = memoryview(x[:, 3])
    labels = _warning(closes, float(ref))
    paid = _opening(x, lag)
    if not paid or abs(paid / float(ref) - 1) > 0.005 + _EPS:
        return labels | {
            "entry": -1,
            "exit": -1,
            "in_price": 0.0,
            "out_price": 0.0,
            "why": _OUTSIDE if paid else _INACTIVE,
            "net": 0.0,
        }
    stop, arm = paid * (0.97 + _EPS), paid * (1.06 - _EPS)
    peak, reason = paid, _TIME
    deadline = lag + 72 * 12
    due = deadline + lag
    for closed_at in range(lag + 1, deadline + 1):
        price = closes[closed_at - 1]
        if not isfinite(price) or price <= 0:
            reason = _GAP
        elif price <= stop:
            reason = _STOP
        elif peak >= arm and price <= peak * (0.975 + _EPS):
            reason = _TRAIL
        else:
            peak = max(peak, price)
            continue
        due = closed_at + lag
        break
    for sold_at in range(due, due + 6):
        sold = _opening(x, sold_at)
        if sold:
            break
    else:
        reason, sold_at, sold = _WRITEOFF, due + 6, 0.0
    fee, impact = (0.002, 0.0015) if lag == 1 else (0.004, 0.003)
    proceeds = sold * (1 - impact) * (1 - fee)
    debit = paid * (1 + impact) * (1 + fee)
    return labels | {
        "entry": lag,
        "exit": sold_at,
        "in_price": paid,
        "out_price": sold,
        "why": reason,
        "net": proceeds / debit - 1,
    }

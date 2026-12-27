"""Independent scalar replay of one 5m warning and one hypothetical order."""

from __future__ import annotations

from math import isfinite, nan

import numpy as np

_EPS = 1e-14
_DAY = 24 * 12
_INACTIVE, _OUTSIDE, _STOP, _TRAIL, _TIME, _GAP, _WRITEOFF = range(7)


def _warning(closes: memoryview, ref: float) -> dict[str, float | int | bool]:
    lead = hit = -1
    disqualified = False
    change = nan
    first = ref * (1.01 - _EPS)
    target = ref * (1.04 - _EPS)
    floor = ref * (0.975 + _EPS)
    for elapsed, close in enumerate(closes[:_DAY], start=1):
        if not isfinite(close) or close <= 0:
            break
        if lead < 0 and close >= first:
            lead = elapsed * 5
        if close <= floor:
            disqualified = True
        elif hit < 0 and not disqualified and close >= target:
            hit = elapsed * 5
    else:
        change = closes[_DAY - 1] / ref - 1
    return {
        "early": lead >= 60 and hit > 0,
        "too_soon": 0 < lead < 60,
        "lead": lead,
        "hit": hit,
        "change24": change,
    }


def _opening(x: np.ndarray, i: int) -> float:
    price = float(x[i, 0])
    if isfinite(price) and price > 0 and x[i, 4] > 0 and x[i, 5] > 0 and x[i, 6] > 0:
        return price
    return 0.0


def _attempt(
    x: np.ndarray, closes: memoryview, ref: float, lag: int
) -> dict[str, float | int]:
    paid = _opening(x, lag)
    if not paid or abs(paid / ref - 1) > 0.005 + _EPS:
        return {
            "entry": -1,
            "exit": -1,
            "in_price": 0.0,
            "out_price": 0.0,
            "net": 0.0,
            "why": _OUTSIDE if paid else _INACTIVE,
        }

    # The first eligible close is one interval after the fill. Check the
    # final close for a gap or price exit before applying the holding limit.
    stop = paid * (0.975 + _EPS)
    activate = paid * (1.03 - _EPS)
    peak = trailing_floor = 0.0
    reason = _TIME
    due = lag + _DAY + lag
    for i in range(lag, lag + _DAY):
        close = closes[i]
        if not isfinite(close) or close <= 0:
            reason = _GAP
        elif close <= stop:
            reason = _STOP
        elif close <= trailing_floor:
            reason = _TRAIL
        else:
            if close >= activate and close > peak:
                peak = close
                trailing_floor = close * (0.9875 + _EPS)
            continue
        due = i + 1 + lag
        break

    when = due
    while when < due + 6:
        received = _opening(x, when)
        if received:
            break
        when += 1
    else:
        # The sixth failed interval has ended, possibly at index 300.
        reason = _WRITEOFF
        received = 0.0

    fee, impact = (0.002, 0.0015) if lag == 1 else (0.004, 0.003)
    spent = paid * (1 + impact) * (1 + fee)
    proceeds = received * (1 - impact) * (1 - fee)
    return {
        "entry": lag,
        "exit": when,
        "in_price": paid,
        "out_price": received,
        "net": proceeds / spent - 1,
        "why": reason,
    }


def reference(x: np.ndarray, ref: float, lag: int = 1) -> dict[str, float | int | bool]:
    """Return warning times in minutes and fill offsets in five-minute bars."""
    if x.ndim != 2 or x.shape[0] < 300 or x.shape[1] != 9:
        raise ValueError("Expected at least 300 rows of nine fields for one asset")
    if lag not in (1, 3) or not isfinite(ref) or ref <= 0:
        raise ValueError("Expected a positive reference and a lag of one or three bars")
    # A strided view yields Python scalars without copying a market panel.
    closes = memoryview(x[:, 3])
    return _warning(closes, float(ref)) | _attempt(x, closes, float(ref), lag)

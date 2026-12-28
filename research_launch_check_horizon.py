"""Independent V12 checks from one liquid group or a single future path."""

from math import isfinite
from statistics import median

import numpy as np

EPS = 1e-14
INACTIVE, OUTSIDE, STOP, TRAIL, TIME, GAP, LOST = range(7)
SUNDAY = 6 * 288 + 20 * 12
WINDOWS = tuple(SUNDAY - day * 288 + 9 for day in range(5))


def clock_features(history: np.ndarray, idx: int) -> tuple[float, float, float, float]:
    """Use the first available close and the closes one day and four hours ago."""
    if (
        history.ndim != 3
        or history.shape[0] != 2016
        or history.shape[2] != 9
        or not isinstance(idx, (int, np.integer))
        or isinstance(idx, bool)
        or not 0 <= idx < history.shape[1]
    ):
        raise ValueError("Expected a week of liquid histories and a valid group index")
    anchors = history[[0, -289, -49], :, 3]
    if not np.isfinite(anchors).all() or (anchors <= 0).any():
        raise ValueError("Missing or invalid historical close")
    first, second = [], []
    for start, day, recent in anchors.T.tolist():
        first.append(day / start - 1)
        second.append(recent / day - 1)
    a, b = first[idx], second[idx]
    return a, b, a - median(first), b - median(second)


def _opening(row: np.ndarray) -> float:
    price = float(row[0])
    if isfinite(price) and price > 0 and row[4] > 0 and row[5] > 0 and row[6] > 0:
        return price
    return 0.0


def attempt(x: np.ndarray, ref: float, lag: int = 1, trailing: bool = False) -> dict:
    """Follow a Monday-Friday warning until the Sunday decision or an earlier exit."""
    if (
        x.ndim != 2
        or x.shape[1] != 9
        or len(x) not in WINDOWS
        or not isfinite(ref)
        or ref <= 0
        or isinstance(lag, bool)
        or not isinstance(lag, (int, np.integer))
        or lag not in (1, 3)
    ):
        raise ValueError(
            "Expected an aligned weekday path, positive reference and lag 1 or 3"
        )
    lag = int(lag)
    paid = _opening(x[lag])
    if not paid or abs(paid / float(ref) - 1) > 0.005 + EPS:
        return {
            "entry": -1,
            "exit": -1,
            "in_price": 0.0,
            "out_price": 0.0,
            "why": OUTSIDE if paid else INACTIVE,
            "net": 0.0,
        }

    # The close at row i becomes available at i+1. The final nine rows
    # allow three bars of latency and six possible liquidation openings.
    request = len(x) - 9
    why = TIME
    peak = 0.0
    for t in range(lag, request):
        close = float(x[t, 3])
        if not isfinite(close) or close <= 0:
            why = GAP
        elif close <= paid * (0.975 + EPS):
            why = STOP
        elif (
            trailing and peak >= paid * (1.03 - EPS) and close <= peak * (0.9875 + EPS)
        ):
            why = TRAIL
        else:
            if trailing and close > peak:
                peak = close
            continue
        request = t + 1
        break

    due = request + lag
    for when in range(due, due + 6):
        final = _opening(x[when])
        if final:
            break
    else:
        when, final, why = due + 6, 0.0, LOST

    buy, sell = (
        (1.002 * 1.0015, 0.998 * 0.9985) if lag == 1 else (1.004 * 1.003, 0.996 * 0.997)
    )
    return {
        "entry": lag,
        "exit": when,
        "in_price": paid,
        "out_price": final,
        "why": why,
        "net": (final * sell) / (paid * buy) - 1,
    }

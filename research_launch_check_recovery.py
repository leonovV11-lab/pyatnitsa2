"""Independent scalar checks of the V11 recovery screen and one execution.
The caller supplies a liquid panel at one decision and handles depth and cash.
"""

from math import isfinite

import numpy as np

from research_launch_panel import COLUMNS

EPS = 1e-14
INACTIVE, OUTSIDE, STOP, TRAIL, TIME, GAP, LOST, PROTECT = range(8)
R4H, RESIDUAL, R1H, TURN, FLOW, R15M, FLOW15 = (
    COLUMNS.index(k)
    for k in (
        "r4h",
        "residual_4h",
        "r1h",
        "turnover_change",
        "flow_change",
        "r15m",
        "flow_15m",
    )
)


def decision(
    features: np.ndarray, symbols: tuple[str, ...], turnover: np.ndarray
) -> list[int]:
    """Return every passing index in priority order before reservations."""
    n = len(symbols)
    if (
        features.shape != (n, len(COLUMNS))
        or turnover.shape != (n,)
        or len(set(symbols)) != n
        or not np.isfinite(features).all()
        or not np.isfinite(turnover).all()
    ):
        raise ValueError("Expected one aligned liquid panel with unique symbols")
    candidates = []
    for i, row in enumerate(features):
        if (
            row[R4H] <= -0.03 + EPS
            and row[RESIDUAL] <= -0.025 + EPS
            and -0.005 - EPS <= row[R1H] <= 0.0075 + EPS
            and row[TURN] > EPS
            and row[FLOW] > EPS
            and row[R15M] > EPS
            and row[FLOW15] > EPS
        ):
            candidates.append((-float(row[FLOW]), -float(turnover[i]), symbols[i], i))
    return [index for *_, index in sorted(candidates)]


def _opening(bar: np.ndarray) -> bool:
    return isfinite(bar[0]) and bar[0] > 0 and bar[4] > 0 and bar[5] > 0 and bar[6] > 0


def attempt(x: np.ndarray, ref: float, lag: int = 1) -> dict:
    """Follow completed closes from the fill bar, then wait for a traded open."""
    if (
        x.shape != (300, 9)
        or not isfinite(ref)
        or ref <= 0
        or isinstance(lag, bool)
        or not isinstance(lag, (int, np.integer))
        or lag not in (1, 3)
    ):
        raise ValueError("Expected 300 spot bars, a positive reference and lag 1 or 3")
    lag = int(lag)
    paid = float(x[lag, 0])
    active = _opening(x[lag])
    if not active or abs(paid / ref - 1) > 0.005 + EPS:
        return {
            "entry": -1,
            "exit": -1,
            "in_price": 0.0,
            "out_price": 0.0,
            "why": OUTSIDE if active else INACTIVE,
            "net": 0.0,
        }

    fee, impact = (0.002, 0.0015) if lag == 1 else (0.004, 0.003)
    buy = (1 + fee) * (1 + impact)
    sell = (1 - fee) * (1 - impact)
    floor = paid * (buy / sell + EPS)
    peak = 0.0
    why = TIME
    for bar in range(lag, lag + 288):
        close = float(x[bar, 3])
        if not isfinite(close) or close <= 0:
            why = GAP
            break
        peak = max(peak, close)
        if close <= paid * (0.975 + EPS):
            why = STOP
            break
        if peak >= paid * (1.03 - EPS) and close <= peak * (0.9875 + EPS):
            why = TRAIL
            break
        if peak >= paid * (1.015 - EPS) and close <= floor:
            why = PROTECT
            break

    # Bar i closes at i + 1. A failed sixth opening is known one bar later.
    due = bar + 1 + lag
    for when in range(due, due + 6):
        if _opening(x[when]):
            price = float(x[when, 0])
            break
    else:
        when, price, why = due + 6, 0.0, LOST
    return {
        "entry": lag,
        "exit": when,
        "in_price": paid,
        "out_price": price,
        "why": why,
        "net": price * sell / (paid * buy) - 1.0,
    }

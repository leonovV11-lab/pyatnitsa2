"""Separate the causal filters from a hindsight upper bound on sales.

The bound may over-allocate cash and count shared liquidity more than once.
Call frontier only after the causal ledger for the day has been finalized.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_universe_cash import (
    MINIMUM,
    SHARE,
    UNIT,
    V27,
    acquire,
    dec,
    traded,
)
from research_launch_universe_features import DAY, HOUR

POLICIES = ("base", "depth", "window", "ready")


def quartile(history: np.ndarray) -> float:
    """Sixth smallest of the previous 24 disjoint hours, including zeros."""
    require(
        history.shape == (DAY,) and np.isfinite(history).all() and (history >= 0).all(),
        "incomplete turnover history",
    )
    return sorted(math.fsum(a) for a in history.reshape(24, HOUR))[5]


def screen(policy: str, offset: int, hour: float, level: float) -> tuple[float, str]:
    require(
        policy in POLICIES
        and 0 <= offset < DAY
        and hour > 0
        and level >= 0
        and math.isfinite(hour + level),
        "bad signal",
    )
    usable = min(hour, level) if policy in ("depth", "ready") else hour
    if offset >= DAY - HOUR or (
        policy in ("window", "ready") and offset > DAY - 7 * HOUR
    ):
        return usable, "late"
    return usable, "small" if usable * V27.cap < MINIMUM else ""


def _profits(rows, steps: int, cost: Decimal):
    # A sale is possible only at the proceeds per unit of a traded bar.
    # Ignore negative margins and the cost of anything left over. Every
    # feasible set of sales is bounded by this fractional greedy allocation.
    pool = []
    best = Decimal(0)
    factor = (1 - dec(V27.impact)) * (1 - dec(V27.fee))
    for r in rows:
        if not traded(r):
            continue
        vol = dec(r[4])
        edge = dec(r[5]) / vol * factor - cost
        if edge > 0:
            best = max(best, edge)
            pool.append((edge, int(vol * SHARE * UNIT)))
    total = Decimal(0)
    left = steps
    for value, cap in sorted(pool, reverse=True):
        n = min(cap, left)
        total += n * value
        left -= n
        if not left:
            break

    def up(amount: Decimal):
        value = float(amount / UNIT)
        return value + 1e-8 + 1e-12 * value

    return up(total), up(steps * best)


def frontier(
    path: np.ndarray, reference: float, hour: float
) -> tuple[str, int, float, float]:
    """Maximum purchase and two upper bounds, solely for retrospective attribution.

    path[0] is the guard bar, path[1] the fill bar. No sale can be requested
    until that bar ends, then the usual sale lag still applies. The last
    allowed sale is in the bar ending at midnight.
    """
    require(
        path.ndim == 2
        and path.shape[1] == 6
        and 2 <= len(path) <= DAY
        and hour * V27.cap >= MINIMUM,
        "invalid diagnostic window",
    )
    f = acquire(V27, reference, hour * V27.cap, path[0], path[1])
    if f.status != "bought":
        return f.status, 0, 0.0, 0.0
    with localcontext() as ctx:
        ctx.prec = 40
        b = path[1]
        price = max(dec(b[0]), dec(b[5]) / dec(b[4])) * (1 + dec(V27.impact))
        lower = price / (1 - dec(V27.fee))
        a, best = _profits(path[2 + V27.lag :], f.steps, lower)
    require(math.isfinite(best) and 0 <= a <= best, "bad exit bound")
    return f.status, f.steps, a, best

"""Causal minute-level execution labels for an already fixed decision.

Indexes refer to the opening minute since the alert. A bar may trigger a
sale only after it closes. No execution label is a ranking input.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from pressure_policy import FEE, HORIZON, IMPACT, Entry, bounds, fresh_plan

LIMIT = HORIZON // 60


@dataclass(frozen=True)
class Costs:
    fee: float = FEE
    impact: float = IMPACT
    delay: int = 1

    def __post_init__(self):
        if not (
            0 <= self.fee < 0.1
            and 0 <= self.impact < 0.1
            and type(self.delay) is int
            and 1 <= self.delay < LIMIT
        ):
            raise ValueError("unsupported execution assumptions")


@dataclass(frozen=True)
class Sale:
    minute: int
    trigger: int
    part: float
    kind: str
    mid: float  # accessible open, capped at level on favourable overshoots
    price: float


@dataclass(frozen=True)
class PathResult:
    reason: str
    price: float = 0.0
    open_mid: float = 0.0
    sales: tuple[Sale, ...] = ()
    mature: int = 0

    def net(self, fee: float) -> float | None:
        if self.reason != "filled":
            return None
        return (
            sum(x.price * x.part for x in self.sales)
            * (1 - fee)
            / (self.price * (1 + fee))
            - 1
        )


def trace(bars: np.ndarray, plan: Entry, costs: Costs) -> PathResult:
    """Read a forward path for the label or execution engine, never for the selector."""
    if len(bars) <= costs.delay or bars.ndim != 2 or bars.shape[1] < 6:
        raise ValueError("not enough execution data")
    active = (bars[:, 4] > 0) & (bars[:, 5] > 0)
    delay = costs.delay
    lo, hi = bounds(plan, costs.fee, costs.impact)
    if hi < lo:
        return PathResult("empty_range")
    if np.any((bars[:delay, 2] <= plan.stop) & active[:delay]):
        return PathResult("cancelled")
    if not active[delay]:
        return PathResult("inactive")
    mid = float(bars[delay, 0])
    paid = mid * (1 + costs.impact)
    if (
        not isfinite(mid)
        or mid <= plan.stop
        or not fresh_plan(plan, paid, paid, costs.fee, costs.impact)
    ):
        return PathResult("outside")
    # Target orders are created from observed touches. Each part is scheduled once.
    ticks = (
        np.flatnonzero(
            active[delay:LIMIT]
            & ((bars[delay:LIMIT, 2] <= plan.stop) | (bars[delay:LIMIT, 1] >= plan.tp1))
        )
        + delay
    )
    scheduled: list[tuple[int, float, str, float]] = []
    remaining = 1.0
    for idx in ticks:
        i = int(idx)
        if bars[i, 2] <= plan.stop:
            scheduled.append((i + 1, remaining, "stop", plan.stop))
            remaining = 0.0
            break
        if remaining == 1.0 and bars[i, 1] >= plan.tp1:
            scheduled.append((i + 1, 0.5, "tp1", plan.tp1))
            remaining = 0.5
        if bars[i, 1] >= plan.tp2:
            scheduled.append((i + 1, remaining, "tp2", plan.tp2))
            remaining = 0.0
            break
    if remaining:
        scheduled.append((LIMIT, remaining, "time", float("inf")))
    sales = []
    for observed, part, kind, threshold in scheduled:
        when = observed + delay
        while when < len(bars) and not active[when]:
            when += 1
        if when >= len(bars):
            return PathResult("open", paid, mid, tuple(sales))
        available = float(bars[when, 0])
        if not isfinite(available) or available <= 0:
            raise ValueError("bad sale price")
        cap = min(available, threshold)
        sales.append(Sale(when, observed, part, kind, cap, cap * (1 - costs.impact)))
    return PathResult(
        "filled", paid, mid, tuple(sales), max(LIMIT + delay, sales[-1].minute) + 1
    )

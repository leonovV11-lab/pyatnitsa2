"""Size and execution of an already funded order on public five-minute bars."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from research_launch_day_trade import BASE, HEAVY, SCALE, Costs, at_most, lots


@dataclass(frozen=True)
class Fill:
    status: str
    price: float = 0.0
    capacity: float = 0.0
    lots: int = 0
    gross: float = 0.0
    impact: float = 0.0
    fee: float = 0.0
    cash: float = 0.0
    partial: bool = False


def live(row):
    return row[4] > 0 and row[5] > 0 and row[6] > 0 and row[3] > 0 and row[0] > 0


def proceeds(n: int, price: float, c: Costs):
    return n / SCALE * price * c.sell


def quantity(q: float) -> int:
    return int(lots(np.array([q]))[0])


def available(qty: float, c: Costs) -> tuple[float, int]:
    # Multiply in decimal before flooring. For .010013 BTC, one percent
    # represents exactly 10,013 lots, one more than a binary product can give.
    x = Decimal(str(float(qty))) * Decimal(str(c.participation))
    if not x.is_finite() or x < 0:
        raise ValueError("invalid volume")
    return float(x), int(x * SCALE)


def buy(reference: float, reserve: float, hour: np.ndarray, c: Costs) -> Fill:
    if (
        hour.shape != (12, 9)
        or not math.isfinite(reference + reserve)
        or reference <= 0
        or reserve <= 0
        or c not in (BASE, HEAVY)
    ):
        raise ValueError("invalid reserved purchase")
    prev = hour[c.lag - 1]
    if not live(prev) or abs(prev[3] / reference - 1) > 0.005 + 1e-14:
        return Fill("guard")
    row = hour[c.lag]
    if not live(row):
        return Fill("absent")
    quote = float(max(row[0], row[5] / row[4]))
    if not at_most(quote * (1 + c.impact), reference * 1.005):
        return Fill("limit", quote)
    capacity, capacity_lots = available(row[4], c)
    demand = reserve / (quote * c.buy)
    n = min(quantity(demand), capacity_lots)
    if not n or not at_most(c.minimum, n / SCALE * (quote * (1 + c.impact))):
        return Fill("small", quote, capacity)
    gross = n / SCALE * quote
    impact = gross * c.impact
    fee = gross * (1 + c.impact) * c.fee
    spent = gross * c.buy
    if spent > reserve + 1e-9 or n / SCALE > capacity:
        raise ArithmeticError("unfunded or oversized entry")
    return Fill(
        "bought", quote, capacity, n, gross, impact, fee, -spent, n < quantity(demand)
    )


def sale(n: int, row: np.ndarray, c: Costs) -> Fill:
    if n <= 0 or row.shape != (9,) or c not in (BASE, HEAVY):
        raise ValueError("invalid exit")
    if not live(row):
        return Fill("absent")
    capacity, capacity_lots = available(row[4], c)
    sold = min(n, capacity_lots)
    if not sold:
        return Fill("small", capacity=capacity)
    price = float(row[5] / row[4])
    gross = sold / SCALE * price
    if sold / SCALE > capacity:
        raise ArithmeticError("oversized exit")
    return Fill(
        "sold",
        price,
        capacity,
        sold,
        gross,
        gross * c.impact,
        gross * (1 - c.impact) * c.fee,
        gross * c.sell,
        sold < n,
    )

"""Historical OKX order model using base units at entry and USDT on sale.

The cash budget and the maximum price are fixed before the execution bar.
Candle volume and VWAP approximate an execution, not an order-book replay.
Each instrument has its own integer count of tradable steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR
from decimal import Decimal as D

import numpy as np

from research_launch_day_trade import Costs
from research_launch_okx_source import Instrument

HORIZON = 72
SELL_FROM = HORIZON - 6


def dec(x):
    return D(str(float(x)))


def floor_step(x, step):
    return int((x / step).to_integral_value(rounding=ROUND_FLOOR))


@dataclass(frozen=True)
class Grid:
    lot: D
    tick: D
    minimum: int

    @classmethod
    def from_item(cls, i: Instrument):
        lot, tick, n = D(i.lot), D(i.tick), D(i.minimum)
        if min(lot, tick, n) <= 0:
            raise ValueError("nonpositive OKX limit")
        return cls(lot, tick, int((n / lot).to_integral_value(rounding=ROUND_CEILING)))


@dataclass(frozen=True)
class Fill:
    status: str
    ref: float = 0.0
    price: float = 0.0
    gross_steps: int = 0
    steps: int = 0
    base_fee: float = 0.0
    dust_qty: float = 0.0
    gross: float = 0.0
    impact: float = 0.0
    fee: float = 0.0
    dust: float = 0.0
    cash: float = 0.0
    capacity: float = 0.0
    partial: bool = False

    def check(self):
        if (
            not math.isclose(
                self.cash,
                self.gross - self.fee - self.impact - self.dust,
                abs_tol=1e-9,
                rel_tol=1e-12,
            )
            or min(self.impact, self.fee, self.dust) < 0
        ):
            raise ArithmeticError("unbalanced fill")
        return self


def live(row):
    return bool(row[6] > 0 and row[4] > 0 and row[5] > 0 and row[3] > 0 and row[0] > 0)


def purchase(g: Grid, reference: float, budget: float, guard, row, c: Costs):
    if not math.isfinite(reference + budget) or reference <= 0 or budget <= 0:
        raise ValueError("invalid budget or quote")
    if not live(guard) or abs(float(guard[3]) / reference - 1) > 0.005 + 1e-14:
        return Fill("guard")
    if not live(row):
        return Fill("absent")
    ref = max(dec(row[0]), dec(row[5]) / dec(row[4]))
    px = g.tick * (ref * (1 + dec(c.impact)) / g.tick).to_integral_value(
        rounding=ROUND_CEILING
    )
    if px > dec(reference) * D("1.005"):
        return Fill("limit", float(ref), float(px))
    cap = dec(row[4]) * dec(c.participation)
    demand = floor_step(dec(budget), px * g.lot)
    gross_steps = min(demand, floor_step(cap, g.lot))
    quantity = gross_steps * g.lot
    base_fee = quantity * dec(c.fee)
    steps = floor_step(quantity - base_fee, g.lot)
    usable = steps * g.lot
    dust = quantity - base_fee - usable
    if steps < g.minimum or quantity * px < dec(c.minimum):
        return Fill("small", float(ref), float(px), capacity=float(cap))
    if quantity * px > dec(budget) or quantity > cap or not 0 <= dust < g.lot:
        raise ArithmeticError("unfunded entry, participation or lot error")
    # Attribute movement to net tradable units, value the fee and dust at
    # the effective price. Their sum is exactly the USDT debited.
    return Fill(
        "bought",
        float(ref),
        float(px),
        gross_steps,
        steps,
        float(base_fee),
        float(dust),
        -float(usable * ref),
        float(usable * (px - ref)),
        float(base_fee * px),
        float(dust * px),
        -float(quantity * px),
        float(cap),
        gross_steps < demand,
    ).check()


def sell(g: Grid, left: int, row, c: Costs):
    if left <= 0:
        raise ValueError("sale without position")
    if not live(row):
        return Fill("absent")
    cap = dec(row[4]) * dec(c.participation)
    n = min(left, floor_step(cap, g.lot))
    ref = dec(row[5]) / dec(row[4])
    px = g.tick * floor_step(ref * (1 - dec(c.impact)), g.tick)
    if n < g.minimum or px <= 0:
        return Fill("small", capacity=float(cap))
    qty = n * g.lot
    fee = qty * px * dec(c.fee)
    if qty > cap:
        raise ArithmeticError("exit over capacity")
    return Fill(
        "sold",
        float(ref),
        float(px),
        n,
        n,
        gross=float(qty * ref),
        impact=float(qty * (ref - px)),
        fee=float(fee),
        cash=float(qty * px - fee),
        capacity=float(cap),
        partial=n < left,
    ).check()


def mark(g: Grid, steps: int, last: float, c: Costs):
    if steps < g.minimum:
        return 0.0
    px = g.tick * floor_step(dec(last) * (1 - dec(c.impact)), g.tick)
    return float(steps * g.lot * px * (1 - dec(c.fee)))


@dataclass(frozen=True)
class Outcome:
    bought: bool
    pnl: float
    left: int = 0
    sales: int = 0
    gross: float = 0.0
    fee: float = 0.0
    impact: float = 0.0
    dust: float = 0.0
    writeoff: float = 0.0


def outcome(g: Grid, ref: float, budget: float, bars: np.ndarray, c: Costs):
    """Reference label on a completed six-hour path, never on current prices."""
    if bars.shape != (HORIZON, 7):
        raise ValueError("incomplete outcome")
    f = purchase(g, ref, budget, bars[c.lag - 1], bars[c.lag], c)
    if not f.steps:
        return Outcome(False, 0.0)
    left = f.steps
    pnl, gross, fee, impact = f.cash, f.gross, f.fee, f.impact
    sales = 0
    for row in bars[SELL_FROM:]:
        s = sell(g, left, row, c)
        left -= s.steps
        pnl += s.cash
        gross += s.gross
        fee += s.fee
        impact += s.impact
        sales += int(s.steps > 0)
        if not left:
            break
    loss = 0.0
    if left:
        price = next(float(r[3]) for r in bars[c.lag :][::-1] if live(r))
        loss = price * float(left * g.lot)
        gross += loss
    if abs(pnl - (gross - fee - impact - f.dust - loss)) > 1e-8:
        raise ArithmeticError("label reconciliation failed")
    return Outcome(True, pnl, left, sales, gross, fee, impact, f.dust, loss)


def extreme(ref: float, bars: np.ndarray, c: Costs, *, free: bool = False):
    """Relaxation only. Perfect foresight under this calendar, no volume caps."""
    if bars.shape != (HORIZON, 7) or not 0 < ref < math.inf:
        raise ValueError("incomplete opportunity path")
    guard, row = bars[c.lag - 1], bars[c.lag]
    if (
        not live(guard)
        or abs(float(guard[3]) / ref - 1) > 0.005 + 1e-14
        or not live(row)
    ):
        return 0.0
    cost, fee = (0.0, 0.0) if free else (c.impact, c.fee)
    price = max(row[0], row[5] / row[4]) * (1 + cost)
    if price > ref * 1.005 + 1e-13 * ref:
        return 0.0
    best = max((r[5] / r[4] for r in bars[SELL_FROM:] if live(r)), default=0.0)
    return max(0.0, float(best / price * (1 - fee) ** 2 * (1 - cost) - 1))

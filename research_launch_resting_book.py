"""Conditional passive fills on historical prints. No live order capability.

The order-size minimum applies before partial execution. A subminimum fill
uses cash even if there is no instantly tradable asset left after fees.
"""

from __future__ import annotations

import math
from decimal import Decimal

from research_launch_adaptive_book import Position
from research_launch_adaptive_features import View
from research_launch_day_book import stamp
from research_launch_day_trade import BASE
from research_launch_okx_fills import Fill, Grid, dec, floor_step, live
from research_launch_resilience_book import Resilient
from research_launch_resting_tape import Fact, limit

PASSIVE = ("strict", "touch", "thin")
ARMS = (*PASSIVE, "market", "covered")


def acquire(arm: str, g: Grid, reference: float, budget: float, guard, row, fact: Fact):
    if (
        arm not in PASSIVE
        or not math.isfinite(reference + budget)
        or min(reference, budget) <= 0
    ):
        raise ValueError("wrong order terms")
    if not fact.covered:
        return Fill("uncovered")
    if not live(guard) or abs(float(guard[3]) / reference - 1) > 0.005 + 1e-14:
        return Fill("guard")
    if not live(row):
        return Fill("absent")
    px = limit(g, reference, guard)
    if fact.bid != px or min(fact.below, fact.equal) < 0 or fact.status != "ok":
        raise ValueError("changed limit or tape")
    if px <= 0 or fact.first <= px:
        return Fill("crossed")
    demand = floor_step(dec(budget), px * g.lot)
    requested = demand * g.lot
    if (
        requested * px < dec(BASE.minimum)
        or floor_step(requested * (1 - dec(BASE.fee)), g.lot) < g.minimum
    ):
        return Fill("small")
    share = Decimal(".005" if arm == "thin" else ".01")
    cap = (fact.below + (fact.equal if arm == "touch" else 0)) * share
    gross_steps = min(demand, floor_step(cap, g.lot))
    if not gross_steps:
        return Fill("queued", capacity=float(cap))
    qty = gross_steps * g.lot
    fee = qty * dec(BASE.fee)
    steps = floor_step(qty - fee, g.lot)
    used = steps * g.lot
    dust = qty - fee - used
    if qty * px > dec(budget) or qty > cap or not 0 <= dust < g.lot:
        raise ArithmeticError("unfunded passive fill")
    return Fill(
        "bought",
        float(px),
        float(px),
        gross_steps,
        steps,
        float(fee),
        float(dust),
        -float(used * px),
        0.0,
        float(fee * px),
        float(dust * px),
        -float(qty * px),
        float(cap),
        gross_steps < demand,
    ).check()


class Resting(Resilient):
    def __init__(self, name, names, grids, start, stop):
        if name not in ARMS:
            raise ValueError("bad passive scenario")
        super().__init__("raw", names, grids, start, stop)
        self.scenario = name

    def buy(self, q: View, est: dict, plan, guard, tape, end, funds):
        j, reserve, rank = plan
        i = int(q.ids[j])
        if self.scenario == "market":
            return super().buy(q, est, plan, guard, tape, end, funds)
        fact = est["evidence"][i]
        if self.scenario == "covered" and fact.covered:
            return super().buy(q, est, plan, guard, tape, end, funds)
        reference = float(q.price[j])
        g = self.grids[i]
        f = (
            Fill("uncovered")
            if self.scenario == "covered"
            else acquire(self.scenario, g, reference, reserve, guard[i], tape[i], fact)
        )
        order = len(self.orders)
        tail = self.tail.get(i, 0)
        self.orders.append(
            {
                "order": order,
                "tick": q.tick,
                "msk": stamp(q.tick),
                "symbol": self.names[i] + "-USDT",
                "rank": rank,
                "reference": reference,
                "hour": float(q.hour[j]),
                "cap": float(q.limit[j]),
                "cash": funds,
                "nav": self.curve[-(BASE.lag + 1)],
                "reserve": reserve,
                "expected": float(est["expected"][j]),
                "p_fill": float(est["p_fill"][j]),
                "p_win": float(est["p_win"][j]),
                "status": f.status,
                "spent": -f.cash,
                "steps": f.steps,
                "prior_tiny": tail,
                "partial": int(f.partial),
                "p_hit": float(est["p_hit"][j]),
                "entry_price": f.price,
                "upper": 1.05 * f.price,
                "lower": 0.98 * f.price,
            }
        )
        # A one-step gross purchase may leave zero steps. Its cost is real.
        if f.status != "bought":
            return
        if i in self.held or tail >= g.minimum or -f.cash > reserve + 1e-8:
            raise ArithmeticError("invalid passive reservation")
        self.tail.pop(i, None)
        self.record(i, end, order, f)
        self.bought += 1
        steps = f.steps + tail
        if steps < g.minimum:
            if steps:
                self.tail[i] = steps
            self.realized += f.cash
            self.deals.append(
                {
                    "order": order,
                    "symbol": self.names[i] + "-USDT",
                    "tick": q.tick,
                    "entry": end,
                    "end": end,
                    "entry_msk": stamp(end),
                    "end_msk": stamp(end),
                    "reason": "tiny",
                    "trigger": 0,
                    "spent": -f.cash,
                    "pnl": f.cash,
                    "left": steps,
                }
            )
            return
        px = float(tape[i, 3])
        self.held[i] = Position(
            order, q.tick, end, steps, -f.cash, f.cash, px, px, end, float(q.trail[j])
        )
        self.peak = max(self.peak, len(self.held))

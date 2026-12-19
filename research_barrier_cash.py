"""Spot-only replay with sub-portfolios sharing one budget and one volume allowance."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal as D
from itertools import groupby

import numpy as np

from research_barrier_data import BAR, DAY, HISTORY, TICK, WEEK, C, O, Q, Series
from research_barrier_grid import EXITS, GRACE, PER_WEEK, SCHEDULES, Policy, consecutive
from research_barrier_mix import Basket
from research_barrier_signals import ENTRIES, Candidates
from research_relay_cash import Assumption, _allocate, _sale, summarize
from research_spot_portfolio import BUDGET, Fees, Terms, price
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

CASES = {
    "base": Assumption(D(".002"), D(".0015"), 1),
    "stress": Assumption(D(".004"), D(".003"), 4),
    "cost": Assumption(D(".004"), D(".003"), 1),
    "delay": Assumption(D(".002"), D(".0015"), 4),
    "raw": Assumption(D(0), D(0), 1),
}
ZERO = D(0)


@dataclass(frozen=True)
class Execution:
    """Optional minute quotes for a frozen schedule. Missing observations stay missing."""

    delay: int
    quotes: dict[tuple[int, str], float]

    def __post_init__(self):
        if self.delay not in (0, 60, 300) or any(
            t % BAR or not math.isfinite(px) or px <= 0 for (t, _), px in self.quotes.items()
        ):
            raise ValueError("Invalid minute quote")

    def get(self, stamp: int, symbol: str) -> D:
        return D(str(self.quotes.get((stamp, symbol), float("nan"))))


@dataclass(frozen=True)
class Exit:
    bar: int
    reason: str
    trigger: int | None
    due: int


def exit_plan(p: Series, a: int, start: int, end: int, side: int, delay: int) -> Exit:
    """Sequential reference implementation. A scheduled liquidation always has priority."""
    loss, gain, trailing = EXITS[side]
    raw = p.x[start, a, O]
    due = start + end
    reason = "time"
    trigger = None
    if not np.isfinite(raw) or delay not in (1, 4) or due + GRACE >= len(p.x):
        raise ValueError("Invalid execution clock or missing opening")
    if side:
        original = D(str(raw))
        stop = original * (1 - D(str(loss)))
        target = original * (1 + D(str(gain)))
        trail_start = original * D("1.03")
        peak = original
        for i in range(start, due - delay - 1):
            c = p.x[i, a, C]
            if not math.isfinite(c):
                continue
            current = D(str(c))
            peak = max(peak, current)
            if loss and current <= stop:
                reason = "stop"
            elif gain and current >= target:
                reason = "target"
            elif trailing and peak >= trail_start and current <= peak * D(".975"):
                reason = "trailing"
            else:
                continue
            trigger = i + 1
            due = trigger + delay
            break
    bar = due
    while bar < due + GRACE and not math.isfinite(p.x[bar, a, O]):
        bar += 1
    return Exit(bar, reason, trigger, due)


def disposal(raw: D, units: D, term: Terms, costs: Fees, limit: D) -> tuple[D, D, int]:
    """Split an oversized exit into whole-lot orders at the same modeled fill, or write off."""
    px, credit = _sale(raw, units, term, costs)
    if not credit:
        return ZERO, ZERO, 0
    if px * units <= limit:
        return px, credit, 1
    max_lots = int(limit // (px * term.step))
    if not max_lots:
        return ZERO, ZERO, 0
    lots = int(units // term.step)
    tickets = (lots + max_lots - 1) // max_lots
    smallest = (lots // tickets) * term.step
    if smallest < term.minimum or smallest * px < term.notional:
        return ZERO, ZERO, 0
    return px, credit, tickets


def _events(rules: list[Policy], weights: tuple[int, ...], z: Candidates, w: int, cash: list[D]):
    events = []
    for j, policy in enumerate(rules):
        if not weights[j]:
            continue
        for tick, end in SCHEDULES[policy.schedule].slots():
            asset = int(z.buys[policy.entry, w, tick]) - 1
            if asset >= 0:
                events.append((tick, j, asset, end))
    # Take the allocation snapshot after earlier slots settle, before any orders at this tick.
    for _, block in groupby(sorted(events), key=lambda e: e[0]):
        now = list(block)
        shares: Counter[int] = Counter()
        for _, j, a, _ in now:
            if cash[j] > 0:
                shares[a] += weights[j]
        for t, j, a, end in now:
            yield t, j, a, end, shares[a]


def replay(
    panels: list[Series],
    z: Candidates,
    basket: Basket,
    case: Assumption,
    *,
    initial: D = BUDGET,
    timed: bool = False,
    omit: frozenset[str] = frozenset(),
    execution: Execution | None = None,
) -> dict:
    consecutive(panels)
    n = sum(p.weeks for p in panels)
    if (
        case.delay not in (1, 4)
        or not initial.is_finite()
        or initial <= 0
        or z.buys.shape != (ENTRIES, n, PER_WEEK)
        or z.regimes.shape != (5, n)
    ):
        raise ValueError("Incompatible clock, decisions or starting capital")
    rules = [Policy.decode(c) for c in basket.members]
    costs = case.costs
    shift = 0 if execution is None else execution.delay
    nav = initial
    weeks: list[dict] = []
    trades: list[dict] = []
    daily: list[float] = []
    for p in panels:
        for local in range(p.weeks):
            w = len(weeks)
            first = HISTORY + local * WEEK
            stamp = p.first + local * WEEK * BAR
            weights = basket.fractions(bool(z.regimes[1, w]), bool(z.regimes[2, w]))
            cash = _allocate(nav, weights)
            # Slots never overlap within a sleeve. Each sleeve can spend only its own cash.
            last_exit = [first - 1] * len(rules)
            before = len(trades)
            marks = [nav] * 7
            missed = skipped = lost = stale = 0
            remaining: dict[tuple[int, int], D] = {}
            for tick, j, a, end, demand in _events(rules, weights, z, w, cash):
                if a >= len(p.symbols):
                    raise ValueError("Unknown instrument")
                if cash[j] <= 0 or p.symbols[a] in omit:
                    continue
                signal = first + tick * TICK
                start = signal + case.delay
                if signal <= last_exit[j]:
                    raise ValueError("Overlapping trades")
                term = p.terms[a]
                raw = D(str(p.x[start, a, O]))
                if execution is not None and raw.is_finite():
                    raw = execution.get(stamp + (start - first) * BAR, p.symbols[a])
                if term is None or not raw.is_finite() or raw <= 0:
                    missed += 1
                    continue
                prior = D(str(math.fsum(p.x[signal - 16 : signal, a, Q])))
                if not prior.is_finite() or prior < 1_000_000:
                    skipped += 1
                    continue
                fraction = D(weights[j]) / demand
                limit = min(prior * D(".001"), p.max_quote[a])
                headroom = remaining.setdefault((tick, a), limit)
                cap = min(cash[j], headroom, fraction * limit)
                buy = price(raw, term, costs, True)
                unit = buy * (1 + costs.fee)
                units = min(cap / unit, term.maximum * fraction) // term.step * term.step
                if units < term.minimum or units * buy < term.notional:
                    skipped += 1
                    continue
                debit = unit * units
                if debit > cap:
                    raise ValueError("Budget or volume exceeded")
                remaining[tick, a] -= debit
                side = 0 if timed else rules[j].exit
                sale = exit_plan(p, a, start, end, side, case.delay)
                if not start < sale.bar < first + WEEK:
                    raise ValueError("Sale outside the week")
                last_exit[j] = sale.bar
                out = D(str(p.x[sale.bar, a, O]))
                if execution is not None and out.is_finite():
                    out = execution.get(stamp + (sale.bar - first) * BAR, p.symbols[a])
                sell, credit, parts = disposal(out, units, term, costs, p.max_quote[a])
                if not credit:
                    lost += 1
                    out = ZERO
                net = credit - debit
                gross = (out - raw) * units
                cash[j] += net
                for d in range(7):
                    boundary = first + (d + 1) * DAY
                    if start >= boundary:
                        continue
                    if sale.bar < boundary:
                        marks[d] += net
                    else:
                        _, value, _ = disposal(
                            D(str(p.x[boundary - 1, a, C])), units, term, costs, p.max_quote[a]
                        )
                        stale += int(not value)
                        marks[d] += value - debit
                trades.append(
                    {
                        "week": w,
                        "code": rules[j].code,
                        "symbol": p.symbols[a],
                        "signal": stamp + (signal - first) * BAR,
                        "entry": stamp + (start - first) * BAR + shift,
                        "exit": stamp + (sale.bar - first) * BAR + shift,
                        "trigger": None if sale.trigger is None else stamp + (sale.trigger - first) * BAR,
                        "reason": sale.reason,
                        "wait": sale.bar - sale.due,
                        "sale_parts": parts,
                        "units": float(units),
                        "open": float(raw),
                        "buy": float(buy),
                        "close": float(out),
                        "sell": float(sell),
                        "debit": float(debit),
                        "credit": float(credit),
                        "net": float(net),
                        "gross": float(gross),
                        "cost": float(gross - net),
                        "lost": not credit,
                    }
                )
            end_nav = sum(cash, ZERO)
            delta = end_nav - nav
            recent = trades[before:]
            if min(cash) < 0 or not math.isclose(
                math.fsum(t["net"] for t in recent), float(delta), abs_tol=1e-8
            ):
                raise ValueError("Ledger mismatch")
            if min(marks) < 0 or not math.isclose(float(marks[-1]), float(end_nav), abs_tol=1e-8):
                raise ValueError("Daily values do not reconcile")
            daily.extend(map(float, marks))
            cost = math.fsum(t["cost"] for t in recent)
            weeks.append(
                {
                    "start": stamp,
                    "start_nav": float(nav),
                    "end_nav": float(end_nav),
                    "net": float(delta),
                    "gross": float(delta) + cost,
                    "cost": cost,
                    "ratio": float(delta / nav) if nav else 0.0,
                    "hit": bool(nav and not lost and delta >= nav * GOAL),
                    "entries": len(recent),
                    "stale": stale,
                    "missed": missed,
                    "skipped": skipped,
                    "lost": lost,
                }
            )
            nav = end_nav
    return {"weeks": weeks, "trades": trades, "daily": daily, "summary": summarize(weeks, trades, daily)}

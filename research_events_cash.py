"""Settle first-trading-hour strategies in a single cash book with fixed weekly shares."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal as D

from research_breadth_cash import round_order
from research_events_data import (
    DAY,
    GRACE,
    HOUR,
    M0,
    M1,
    M5,
    WEEK,
    C,
    Launch,
    O,
    Q,
    Rule,
    plans,
)
from research_relay_cash import Assumption, summarize
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

CASES = {
    "base": Assumption(D(".002"), D(".003"), 1),
    "stress": Assumption(D(".004"), D(".006"), 3),
    "cost": Assumption(D(".004"), D(".006"), 1),
    "delay": Assumption(D(".002"), D(".003"), 3),
    "raw": Assumption(D(0), D(0), 1),
}
ZERO = D(0)
MINIMUM = D(10)
COLUMNS = {None: O, 0: M0, 1: M1, 5: M5}


@dataclass(frozen=True)
class Fill:
    quantity: D
    price: D
    debit: D


def purchase(raw: float, capital: D, turnover: float, c: Assumption) -> Fill | None:
    if not math.isfinite(raw) or raw <= 0 or capital <= 0 or not math.isfinite(turnover) or turnover <= 0:
        return None
    price = round_order(D(str(raw)) * (1 + c.impact), True)
    budget = min(capital, D(str(turnover)) / 1000)
    unit = price * (1 + c.fee)
    size = round_order(budget / unit, False)
    if size * price < MINIMUM:
        return None
    if size * unit > budget:
        raise ArithmeticError("Overcommitted capital")
    return Fill(size, price, size * unit)


def sale(raw: float, size: D, c: Assumption) -> tuple[D, D]:
    if not math.isfinite(raw) or raw <= 0:
        return ZERO, ZERO
    price = round_order(D(str(raw)) * (1 - c.impact), False)
    if price * size < MINIMUM:
        return ZERO, ZERO
    return price, size * price * (1 - c.fee)


def replay(
    items: list[Launch],
    rule: Rule,
    case: str,
    first: int,
    weeks: int,
    *,
    initial: D = BUDGET,
    minute: int | None = None,
) -> dict:
    if case not in CASES or minute not in COLUMNS or not initial.is_finite() or initial <= 0:
        raise ValueError("Invalid execution assumptions")
    decisions = plans(items, rule, first, weeks)
    c = CASES[case]
    col = COLUMNS[minute]
    offset = (minute or 0) * 60
    daily: list[float] = []
    trades: list[dict] = []
    rows: list[dict] = []
    nav = initial
    for w, events in enumerate(decisions):
        start = first + w * WEEK
        idle = [start - 1] * rule.seats
        cash = [nav / rule.seats] * rule.seats
        cash[-1] = nav - sum(cash[:-1], ZERO)
        marks = [nav] * 7
        missed = lost = skipped = stale = 0
        before = len(trades)
        for e in events:
            signal = e.first + rule.observe * HOUR
            # Reserve at decision time. Precomputed proceeds cannot enter a new order before settlement.
            cap = D(str(e.x[rule.observe - 1, Q])) / 1000
            minimum_debit = MINIMUM * (1 + c.fee)
            j = next(
                (k for k, free in enumerate(idle) if free < signal and min(cash[k], cap) >= minimum_debit),
                None,
            )
            if j is None:
                skipped += 1
                continue
            t = rule.observe + c.delay
            entry = e.first + t * HOUR + offset
            op = float(e.x[t, col])
            ticket = purchase(op, cash[j], float(e.x[rule.observe - 1, Q]), c)
            if ticket is None:
                missed += 1
                # A missing hourly observation is known only after the hour has passed.
                idle[j] = entry + (60 if minute is not None else HOUR) - 1
                continue
            qty = ticket.quantity
            close = t + rule.hold
            due = close
            while close < due + GRACE and not math.isfinite(e.x[close, col]):
                close += 1
            raw = float(e.x[close, col])
            px, credit = sale(raw, qty, c)
            exit_time = e.first + close * HOUR + offset
            if exit_time >= start + WEEK:
                raise ValueError("Sale outside the week")
            if not credit:
                lost += 1
            idle[j] = exit_time if math.isfinite(raw) else e.first + (close + 1) * HOUR - 1
            net = credit - ticket.debit
            gross = qty * ((D(str(raw)) if math.isfinite(raw) else ZERO) - D(str(op)))
            cash[j] += net
            for day in range(7):
                cut = start + (day + 1) * DAY
                if cut <= entry:
                    continue
                if cut > exit_time:
                    marks[day] += net
                else:
                    price = float(e.x[(cut - e.first) // HOUR - 1, C])
                    if not math.isfinite(price):
                        stale += 1
                    marks[day] += sale(price, qty, c)[1] - ticket.debit
            trades.append(
                {
                    "week": w,
                    "code": rule.family,
                    "slot": j,
                    "symbol": e.symbol,
                    "signal": signal,
                    "entry": entry,
                    "exit": exit_time,
                    "units": float(qty),
                    "open": op,
                    "buy": float(ticket.price),
                    "close": raw if math.isfinite(raw) else 0.0,
                    "sell": float(px),
                    "debit": float(ticket.debit),
                    "credit": float(credit),
                    "net": float(net),
                    "gross": float(gross),
                    "cost": float(gross - net),
                    "lost": not credit,
                    "delay_hours": close - due,
                }
            )
        end = sum(cash, ZERO)
        delta = end - nav
        week = trades[before:]
        cost = math.fsum(t["cost"] for t in week)
        if (
            min(marks) < D("-1e-14")
            or not math.isclose(float(end), float(marks[-1]), abs_tol=1e-12)
            or not math.isclose(float(delta), math.fsum(t["net"] for t in week), abs_tol=1e-9)
        ):
            raise ArithmeticError("Unsettled cash book")
        daily.extend(float(max(v, ZERO)) for v in marks)
        rows.append(
            {
                "start": start,
                "start_nav": float(nav),
                "end_nav": float(end),
                "net": float(delta),
                "gross": float(delta) + cost,
                "cost": cost,
                "entries": len(week),
                "missed": missed,
                "lost": lost,
                "skipped": skipped,
                "stale": stale,
                "ratio": float(delta / nav) if nav else 0.0,
                "hit": bool(nav and not lost and delta >= nav * GOAL),
            }
        )
        nav = end
    return {"weeks": rows, "daily": daily, "trades": trades, "summary": summarize(rows, trades, daily)}

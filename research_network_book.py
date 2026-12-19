"""Causal daily trades and an end-of-day liquidation value, with no reset on Monday."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal as D

import numpy as np

from research_breadth_cash import round_order
from research_network_data import (
    DAY,
    WARM,
    WEEK,
    C,
    O,
    Rule,
    Signals,
    Tape,
    changes,
    observed,
)
from research_relay_cash import Assumption, Cases, summarize
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

CASES = Cases
ZERO = D(0)
MINIMUM = D(10)
HOUR = 3600


@dataclass(frozen=True)
class Entry:
    price: D
    qty: D
    cost: D


@dataclass(frozen=True)
class Position:
    ticket: Entry
    start: int
    opened: int
    signal: int
    raw: D


def trade(raw: float, cash: D, turnover: float, c: Assumption) -> Entry | None:
    if min(raw, turnover) <= 0 or not math.isfinite(raw) or not math.isfinite(turnover) or cash <= 0:
        return None
    price = round_order(D(str(raw)) * (1 + c.impact), True)
    unit = price * (1 + c.fee)
    cap = min(cash, D(str(turnover)) / 1000)
    qty = round_order(cap / unit, False)
    cost = unit * qty
    if qty * price < MINIMUM:
        return None
    if cost > cap:
        raise ArithmeticError("Volume or cash exceeded")
    return Entry(price, qty, cost)


def dispose(raw: float, qty: D, c: Assumption) -> tuple[D, D]:
    if not math.isfinite(raw) or raw <= 0:
        return ZERO, ZERO
    price = round_order(D(str(raw)) * (1 - c.impact), False)
    return price, qty * price * (1 - c.fee)


def perfect(p: Tape) -> dict:
    """Reference with perfect hindsight on the fixed 09:00 grid. No fills, fees or sale delays."""
    gross = []
    daily = p.hourly[WARM:, 9, :, O]
    for i in range(0, p.days, 7):
        a, b = WARM + i - 1, WARM + i + 6
        series = np.vstack([p.hourly[a, 23, :, C], daily[i : i + 7], p.hourly[b, 23, :, C]])
        if np.isfinite(series).all():
            growth = np.maximum((series[1:] / series[:-1]).max(axis=1), 1.0)
            gross.append(float(growth.prod()))
        else:
            gross.append(None)
    complete = [g for g in gross if g is not None]
    return {
        "factors": gross,
        "complete": len(complete),
        "unpriced": len(gross) - len(complete),
        "hits": sum(g >= 1 + float(GOAL) for g in complete),
    }


def replay(p: Tape, rule: Rule, data: Signals, mode: str, case: str) -> dict:
    if case not in CASES:
        raise ValueError("Invalid execution cost")
    c = CASES[case]
    enter, leave = changes(rule, data, mode)
    if enter.shape != (p.days, len(p.symbols)) or data.turnover.shape != enter.shape:
        raise ValueError("Signals must agree with the venue calendar")
    closes, age = observed(p)
    n = len(p.symbols)
    cash = [BUDGET / n] * n
    positions: dict[int, Position] = {}
    daily = []
    weeks = []
    trades = []
    sizes = []
    nav = BUDGET
    theoretical = BUDGET
    costs = ZERO
    bad_cut = False
    for w in range(p.days // 7):
        begin = p.first + w * WEEK
        start = nav
        before = theoretical
        expenses = costs
        invalid_start = bad_cut
        opened = len(positions)
        entries = missed = lost = skipped = stale = exposed = oldest = 0
        count = len(trades)
        for day in range(w * 7, (w + 1) * 7):
            now = p.first + day * DAY
            signal = now + 8 * HOUR
            final = day == p.days - 1
            holding = bool(positions)
            for i, sym in enumerate(p.symbols):
                sell = i in positions
                if sell and not (leave[day, i] or final):
                    continue
                if not sell and (not enter[day, i] or final or cash[i] < MINIMUM):
                    continue
                planned = 8 + c.delay
                h = next(
                    (k for k in range(planned, planned + 3) if math.isfinite(p.hourly[WARM + day, k, i, O])),
                    None,
                )
                if h is None:
                    missed += 1
                    if not sell or not final:
                        continue
                    h = planned + 2
                stamp = now + h * HOUR
                value = float(p.hourly[WARM + day, h, i, O])
                turnover = float(data.turnover[day, i])
                if not sell:
                    part = trade(value, cash[i], turnover, c)
                    if part is None:
                        skipped += 1
                        continue
                    costs += part.cost - D(str(value)) * part.qty
                    positions[i] = Position(part, w, stamp, signal, D(str(value)))
                    entries += 1
                    cash[i] -= part.cost
                    holding = True
                    continue
                pos = positions[i]
                ticket = pos.ticket
                px, credit = dispose(value, ticket.qty, c)
                if px * ticket.qty < MINIMUM:
                    if not final:
                        skipped += 1
                        continue
                    lost += 1
                    px = credit = ZERO
                raw = D(str(value)) if credit else ZERO
                if turnover > 0 and credit:
                    sizes.append(float(credit) / turnover)
                costs += ticket.qty * raw - credit
                cash[i] += credit
                del positions[i]
                net = credit - ticket.cost
                gross = ticket.qty * (raw - pos.raw)
                trades.append(
                    {
                        "week": pos.start,
                        "sale_week": w,
                        "symbol": sym,
                        "code": mode,
                        "signal": pos.signal,
                        "entry": pos.opened,
                        "exit": stamp,
                        "exit_signal": signal,
                        "open": float(pos.raw),
                        "close": float(raw),
                        "buy": float(ticket.price),
                        "sell": float(px),
                        "units": float(ticket.qty),
                        "debit": float(ticket.cost),
                        "credit": float(credit),
                        "gross": float(gross),
                        "net": float(net),
                        "cost": float(gross - net),
                        "lost": not credit,
                        "terminal": final,
                    }
                )
            if min(cash) < 0:
                raise ValueError("Borrowed cash")
            exposed += int(holding)
            nav = sum(cash, ZERO)
            theoretical = nav + costs
            bad_cut = False
            row = (WARM + day) * 24 + 23
            for i, pos in positions.items():
                mark = float(closes[row, i])
                elapsed = int(age[row, i])
                if not math.isfinite(mark):
                    raise ValueError("No current or prior mark")
                if elapsed:
                    stale += 1
                oldest = max(elapsed, oldest)
                px, net_sale = dispose(mark, pos.ticket.qty, c)
                bad_cut |= bool(elapsed or px * pos.ticket.qty < MINIMUM)
                nav += net_sale
                theoretical += pos.ticket.qty * D(str(mark))
            daily.append(float(nav))
        delta = nav - start
        gross = theoretical - before
        weeks.append(
            {
                "start": begin,
                "start_nav": float(start),
                "end_nav": float(nav),
                "net": float(delta),
                "gross": float(gross),
                "cost": float(gross - delta),
                "charged": float(costs - expenses),
                "entries": entries,
                "missed": missed,
                "skipped": skipped,
                "lost": lost,
                "stale": stale,
                "exposed": exposed,
                "age_max": oldest,
                "open_start": opened,
                "open_end": len(positions),
                "sales": len(trades) - count,
                "realized": math.fsum(t["net"] for t in trades[count:]),
                "uncertain": bad_cut or invalid_start,
                "ratio": float(delta / start) if start else 0.0,
                "hit": bool(start and not (lost or bad_cut or invalid_start) and delta >= start * GOAL),
            }
        )
    if positions or not math.isclose(math.fsum(t["net"] for t in trades), float(nav - BUDGET), abs_tol=1e-8):
        raise ValueError("Unsettled cash or positions")
    if not math.isclose(math.fsum(r["cost"] for r in weeks), float(costs), abs_tol=1e-8):
        raise ArithmeticError("Unreconciled liquidation reserve")
    trades.sort(key=lambda t: (t["entry"], t["symbol"]))
    s = summarize(weeks, trades, daily)
    s.update(
        active=sum(bool(w["exposed"]) for w in weeks),
        idle=sum(not w["exposed"] for w in weeks),
        exposed_days=sum(w["exposed"] for w in weeks),
        max_exit_share=max(sizes, default=0.0),
        uncertain=sum(w["uncertain"] for w in weeks),
        flat_hits=sum(1 for w in weeks if w["hit"] and not w["open_start"] and not w["open_end"]),
        realized_hits=sum(
            1
            for w in weeks
            if not w["lost"] and w["start_nav"] and D(str(w["realized"])) >= D(str(w["start_nav"])) * GOAL
        ),
    )
    return {"summary": s, "weeks": weeks, "trades": trades, "daily": daily}

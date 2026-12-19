"""Execution sensitivity with last available daily turnover limits on both sides."""

from __future__ import annotations

import math
from decimal import Decimal as D

import numpy as np

from research_breadth_cash import round_order
from research_experts_book import MIN, Account, Flow, buy, plan, sales, value
from research_experts_data import DAY, MARK, WARM, Market, Q
from research_network_book import dispose
from research_relay_cash import Assumption, Cases
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL


def size(qty: D, total: D, price: D, turnover: float) -> D:
    """Never relax the notional limit to close a dust remainder."""
    if qty <= 0 or qty > total or price <= 0:
        raise ValueError("Invalid liquidation")
    if not math.isfinite(turnover) or turnover <= 0:
        return D(0)
    capacity = D(str(turnover)) / 1000
    if qty * price > capacity:
        qty = round_order(capacity / price, False)
    if qty < total and (total - qty) * price < MIN:
        if total * price <= capacity:
            return total
        left = total - MIN / price
        qty = round_order(left, False) if left > 0 else D(0)
    if qty * price < MIN or (qty < total and (total - qty) * price < MIN):
        return D(0)
    if qty * price > capacity:
        raise ArithmeticError("Sale exceeds turnover limit")
    return qty


def restrict(
    a: Account,
    w: Flow,
    sell: dict[int, D],
    tape: np.ndarray,
    k: int,
    vol: np.ndarray,
    c: Assumption,
) -> tuple[dict[int, D], int]:
    orders = {}
    limited = 0
    for i, qty in sell.items():
        raw = float(tape[i, k])
        if not math.isfinite(raw):
            orders[i] = qty
            continue
        lot = a.holdings[i]
        px, _ = dispose(raw, qty, c)
        requested = lot.qty if (lot.qty - qty) * px < MIN else qty
        amount = size(requested, lot.qty, px, float(vol[i]))
        if amount < requested:
            limited += int(requested * px >= MIN)
            lot.pending |= requested == lot.qty
        if not amount:
            w.skipped += 1
            continue
        orders[i] = amount
    return orders, limited


def constrained(
    p: Market,
    target: np.ndarray,
    key: str,
    a: Account,
    marks: np.ndarray,
    age: np.ndarray,
    week: int,
    mode: str = "mondays",
):
    """Run one week with the existing position, cost basis and terminal write-off logic."""
    flow = Flow()
    old = a.bad
    before, gross, spent = a.nav, a.gross, a.costs
    count = len(a.holdings)
    c = Cases[key]
    k = (c.delay - 1) // 2
    capped = 0
    for t in range(week * 7, week * 7 + 7):
        stamp = p.first + t * DAY
        final = t == p.days - 1
        close = final or (mode == "settled" and t % 7 == 6)
        rebalance = mode != "mondays" or t % 7 == 0
        sell, need = plan(a, target[t], rebalance, close, c)
        held = bool(a.holdings)
        vol = p.x[WARM + t - 1, :, Q]
        tape = p.x[WARM + t]
        orders, n = restrict(a, flow, sell, tape, k, vol, c)
        capped += n
        sales(a, flow, tape, k, vol, orders, c, stamp, week, mode, final)
        buy(a, flow, p, t, k, vol, need, c, stamp, week)
        flow.days += int(held or bool(a.holdings))
        value(a, flow, marks[t], age[t], tape[:, MARK], c, stamp, week, mode, final)
    if a.max_part > 0.001 or a.unknown:
        raise ArithmeticError("Unfunded sale relative to turnover")
    net = a.nav - before
    result = a.gross - gross
    bad = a.bad or old
    a.weeks.append(
        {
            "start": p.first + week * 7 * DAY,
            "start_nav": float(before),
            "end_nav": float(a.nav),
            "net": float(net),
            "gross": float(result),
            "cost": float(result - net),
            "charged": float(a.costs - spent),
            "entries": flow.entries,
            "purchases": flow.purchases,
            "sales": flow.sales,
            "partials": flow.parts,
            "skipped": flow.skipped,
            "lost": flow.lost,
            "missed": flow.missed,
            "stale": flow.stale,
            "open_start": count,
            "open_end": len(a.holdings),
            "exposed": flow.days,
            "age_max": flow.age,
            "uncertain": bad,
            "realized": float(flow.realized),
            "ratio": float(net / before) if before else 0.0,
            "hit": bool(before and not bad and not flow.lost and net >= before * GOAL),
            "capped": capped,
        }
    )

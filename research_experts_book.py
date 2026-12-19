"""Shared spot wallet for netted expert targets. Morning sales precede any new purchases."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal as D

import numpy as np

from research_breadth_cash import round_order
from research_experts_data import DAY, MARK, WARM, Market, Q, previous
from research_experts_votes import MIXES, NAMES
from research_network_book import Entry, dispose, trade
from research_relay_cash import Assumption, Cases, summarize
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

ZERO = D(0)
MIN = D(10)
BAND = D(".03")
HOUR = 3600


@dataclass
class Position:
    symbol: str
    qty: D = ZERO
    value: D = ZERO
    invested: D = ZERO
    cost_basis: D = ZERO
    proceeds: D = ZERO
    turnover: D = ZERO
    buys: list[dict] = field(default_factory=list)
    fills: list[dict] = field(default_factory=list)
    stale: bool = False
    pending: bool = False

    def add(self, order: Entry, raw: D, sig: int, stamp: int, week: int):
        self.qty += order.qty
        self.invested += order.cost
        self.cost_basis += order.cost
        self.turnover += order.qty
        self.buys.append(
            {
                "week": week,
                "signal": sig,
                "time": stamp,
                "price": float(order.price),
                "raw": float(raw),
                "qty": float(order.qty),
                "debit": float(order.cost),
            }
        )

    def cut(
        self,
        qty: D,
        net: D,
        px: D,
        raw: D,
        sig: int,
        stamp: int,
        week: int,
        reason: str,
    ) -> D:
        if qty <= 0 or qty > self.qty or self.buys[-1]["time"] >= stamp or net < 0:
            raise ValueError("Invalid sale")
        delta = self.cost_basis if qty == self.qty else self.cost_basis * qty / self.qty
        self.cost_basis -= delta
        self.proceeds += net
        self.qty -= qty
        self.fills.append(
            {
                "week": week,
                "time": stamp,
                "signal": sig,
                "reason": reason,
                "price": float(px),
                "raw": float(raw),
                "qty": float(qty),
                "basis": float(delta),
                "credit": float(net),
                "net": float(net - delta),
            }
        )
        return net - delta

    def close(self, mode: str, terminal: bool) -> dict:
        if self.qty or self.cost_basis:
            raise ValueError("Unsettled transaction")
        first = self.buys[0]
        last = self.fills[-1]
        units = float(self.turnover)

        def mean(side: list[dict], field: str):
            return math.fsum(q[field] * q["qty"] for q in side) / units

        net = float(self.proceeds - self.invested)
        start = mean(self.buys, "raw")
        end = mean(self.fills, "raw")
        gross = math.fsum(
            [
                *(q["qty"] * q["raw"] for q in self.fills),
                *(-q["qty"] * q["raw"] for q in self.buys),
            ]
        )
        return {
            "week": first["week"],
            "sale_week": last["week"],
            "symbol": self.symbol,
            "code": mode,
            "signal": first["signal"],
            "entry": first["time"],
            "exit": last["time"],
            "exit_signal": last["signal"],
            "open": start,
            "close": end,
            "buy": mean(self.buys, "price"),
            "sell": mean(self.fills, "price"),
            "units": units,
            "debit": float(self.invested),
            "credit": float(self.proceeds),
            "gross": gross,
            "net": net,
            "cost": gross - net,
            "lost": last["reason"] == "missing",
            "reason": last["reason"],
            "terminal": terminal,
            "buys": self.buys,
            "fills": self.fills,
        }


@dataclass
class Flow:
    purchases: int = 0
    entries: int = 0
    sales: int = 0
    parts: int = 0
    lost: int = 0
    missed: int = 0
    skipped: int = 0
    stale: int = 0
    age: int = 0
    days: int = 0
    realized: D = ZERO


@dataclass
class Account:
    cash: D = BUDGET
    nav: D = BUDGET
    costs: D = ZERO
    gross: D = BUDGET
    holdings: dict[int, Position] = field(default_factory=dict)
    daily: list[float] = field(default_factory=list)
    weeks: list[dict] = field(default_factory=list)
    trades: list[dict] = field(default_factory=list)
    bad: bool = False
    max_open: int = 0
    max_part: float = 0.0
    unknown: int = 0


def plan(
    a: Account, target: np.ndarray, active: bool, force: bool, c: Assumption
) -> tuple[dict[int, D], dict[int, D]]:
    """Quantities for sales, budgets for purchases. Independent of today's fills."""
    need = {}
    sale = {}
    for i in sorted({int(x) for x in np.flatnonzero(target)} | set(a.holdings)):
        lot = a.holdings.get(i)
        if lot and (force or lot.pending or lot.stale):
            sale[i] = lot.qty
            continue
        if not active or force:
            continue
        desired = D(str(float(target[i]))) * a.nav
        old = lot.value if lot else ZERO
        delta = desired - old
        if lot and not desired:
            sale[i] = lot.qty
        elif not delta or abs(delta) < a.nav * BAND:
            continue
        elif delta > 0:
            need[i] = delta
        elif lot and old > 0:
            q = round_order(lot.qty * (-delta) / old, False)
            remain = (lot.qty - q) * old / lot.qty / (1 - c.fee)
            sale[i] = q if remain >= MIN else lot.qty
    if set(need) & set(sale):
        raise ValueError("Opposing same-day orders")
    return sale, need


def record(
    a: Account,
    w: Flow,
    k: int,
    q: D,
    px: D,
    raw: D,
    cash: D,
    sg: int,
    tm: int,
    week: int,
    mode: str,
    why: str,
    final: bool,
):
    pos = a.holdings[k]
    w.realized += pos.cut(q, cash, px, raw, sg, tm, week, why)
    a.cash += cash
    a.costs += q * raw - cash
    if why == "missing":
        w.lost += 1
    else:
        w.sales += 1
    if pos.qty:
        w.parts += 1
        return
    a.trades.append(pos.close(mode, final))
    del a.holdings[k]


def sales(
    a: Account,
    w: Flow,
    x: np.ndarray,
    k: int,
    vol: np.ndarray,
    sell: dict[int, D],
    c: Assumption,
    sg: int,
    week: int,
    mode: str,
    final: bool,
):
    for i, qty in sell.items():
        lot = a.holdings[i]
        raw = float(x[i, k])
        if not math.isfinite(raw):
            w.missed += 1
            lot.pending |= qty == lot.qty
            continue
        px, value = dispose(raw, qty, c)
        if qty < lot.qty and (lot.qty - qty) * px < MIN:
            qty = lot.qty
            px, value = dispose(raw, qty, c)
        if px * qty < MIN:
            w.skipped += 1
            lot.pending |= qty == lot.qty
            continue
        why = "terminal" if final else "resize" if qty < lot.qty else "exit"
        stamp = sg + (1 + 2 * k) * HOUR
        if vol[i] > 0:
            a.max_part = max(a.max_part, float(value) / float(vol[i]))
        else:
            a.unknown += 1
        record(a, w, i, qty, px, D(str(raw)), value, sg, stamp, week, mode, why, final)


def buy(
    a: Account,
    w: Flow,
    m: Market,
    t: int,
    k: int,
    vol: np.ndarray,
    need: dict[int, D],
    c: Assumption,
    sg: int,
    week: int,
):
    # Allocate from the settled cash once. A failed order cannot enlarge another order.
    if not need:
        return
    free = max(0, 8 - len(a.holdings))
    permitted = set(a.holdings)
    candidates = sorted(
        (i for i in need if i not in permitted), key=lambda i: (-need[i], i)
    )
    permitted.update(candidates[:free])
    required = sum((amount for i, amount in need.items() if i in permitted), ZERO)
    if not required:
        w.skipped += len(need)
        return
    scale = min(D(1), a.cash / required)
    for i, missing in need.items():
        amount = min(a.cash, scale * missing)
        if amount < MIN or i not in permitted:
            w.skipped += 1
            continue
        raw = float(m.x[WARM + t, i, k + 1])
        if not math.isfinite(raw):
            w.missed += 1
            continue
        order = trade(raw, amount, float(vol[i]), c)
        if not order:
            w.skipped += 1
            continue
        if i not in a.holdings:
            w.entries += 1
            a.holdings[i] = Position(m.names[i])
        if a.holdings[i].pending:
            raise ArithmeticError("Purchase during a pending liquidation")
        w.purchases += 1
        a.cash -= order.cost
        a.costs += order.cost - D(str(raw)) * order.qty
        a.holdings[i].add(order, D(str(raw)), sg, sg + (3 + 2 * k) * HOUR, week)


def value(
    a: Account,
    w: Flow,
    marks: np.ndarray,
    age: np.ndarray,
    closes: np.ndarray,
    c: Assumption,
    sg: int,
    week: int,
    mode: str,
    final: bool,
):
    if a.cash < 0 or len(a.holdings) > 8:
        raise ArithmeticError("Unfunded purchases")
    a.max_open = max(a.max_open, len(a.holdings))
    a.nav = a.cash
    a.gross = a.cash + a.costs
    a.bad = False
    for i, lot in list(a.holdings.items()):
        gap = int(age[i])
        w.stale += int(not math.isfinite(closes[i]))
        w.age = max(w.age, gap)
        if gap >= 7 or final:
            record(
                a,
                w,
                i,
                lot.qty,
                ZERO,
                ZERO,
                ZERO,
                sg,
                sg + DAY - 1,
                week,
                mode,
                "missing",
                final,
            )
            continue
        raw = float(marks[i])
        if not math.isfinite(raw):
            raise ValueError("No current or prior value")
        px, lot.value = dispose(raw, lot.qty, c)
        lot.stale = not math.isfinite(closes[i])
        a.bad |= lot.stale or px * lot.qty < MIN
        a.nav += lot.value
        a.gross += lot.qty * D(str(raw))
    a.daily.append(float(a.nav))


def week_run(
    m: Market,
    target: np.ndarray,
    mode: str,
    key: str,
    a: Account,
    marks: np.ndarray,
    age: np.ndarray,
    week: int,
):
    w = Flow()
    old = a.bad
    before = a.nav
    gross = a.gross
    spent = a.costs
    count = len(a.holdings)
    c = Cases[key]
    k = (c.delay - 1) // 2
    for t in range(week * 7, week * 7 + 7):
        stamp = m.first + t * DAY
        final = t == m.days - 1
        close = final or (mode == "settled" and t % 7 == 6)
        rebalance = mode != "mondays" or t % 7 == 0
        sell, need = plan(a, target[t], rebalance, close, c)
        held = bool(a.holdings)
        vol = m.x[WARM + t - 1, :, Q]
        sales(a, w, m.x[WARM + t], k, vol, sell, c, stamp, week, mode, final)
        buy(a, w, m, t, k, vol, need, c, stamp, week)
        w.days += int(held or bool(a.holdings))
        value(
            a, w, marks[t], age[t], m.x[WARM + t, :, MARK], c, stamp, week, mode, final
        )
    delta = a.nav - before
    result = a.gross - gross
    bad = a.bad or old
    a.weeks.append(
        {
            "start": m.first + week * 7 * DAY,
            "start_nav": float(before),
            "end_nav": float(a.nav),
            "net": float(delta),
            "gross": float(result),
            "cost": float(result - delta),
            "charged": float(a.costs - spent),
            "entries": w.entries,
            "purchases": w.purchases,
            "sales": w.sales,
            "partials": w.parts,
            "skipped": w.skipped,
            "lost": w.lost,
            "missed": w.missed,
            "stale": w.stale,
            "open_start": count,
            "open_end": len(a.holdings),
            "exposed": w.days,
            "age_max": w.age,
            "uncertain": bad,
            "realized": float(w.realized),
            "ratio": float(delta / before) if before else 0.0,
            "hit": bool(before and not bad and not w.lost and delta >= before * GOAL),
        }
    )


def replay(
    m: Market,
    target: np.ndarray,
    key: str,
    mode: str,
    observed: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    if key not in Cases or mode not in (*NAMES, *MIXES):
        raise ValueError("Unknown costs or mode")
    if (
        target.shape != (m.days, len(m.names))
        or not np.isfinite(target).all()
        or np.any(target < 0)
        or np.any(target.sum(1) > 1 + 1e-10)
        or (np.count_nonzero(target, axis=1) > 8).any()
    ):
        raise ValueError("Invalid weights, balance or universe")
    marks, age = previous(m) if observed is None else observed
    a = Account()
    for week in range(m.days // 7):
        week_run(m, target, mode, key, a, marks, age, week)
    a.trades.sort(key=lambda t: (t["entry"], t["symbol"]))
    s = summarize(a.weeks, a.trades, a.daily)
    active = sum(w["exposed"] > 0 for w in a.weeks)
    s.update(
        active=active,
        idle=len(a.weeks) - active,
        flat_hits=sum(
            1 for w in a.weeks if w["hit"] and not (w["open_start"] or w["open_end"])
        ),
        purchases=sum(w["purchases"] for w in a.weeks),
        sales=sum(w["sales"] for w in a.weeks),
        partials=sum(w["partials"] for w in a.weeks),
        uncertain=sum(w["uncertain"] for w in a.weeks),
        max_positions=a.max_open,
        max_exit_share=a.max_part,
        unknown_volume=a.unknown,
    )
    if (
        a.holdings
        or s["trades"] != sum(w["entries"] for w in a.weeks)
        or not math.isclose(
            math.fsum(t["net"] for t in a.trades),
            float(a.cash - BUDGET),
            abs_tol=1.0e-8,
        )
        or not math.isclose(
            math.fsum(w["realized"] for w in a.weeks),
            float(a.cash - BUDGET),
            abs_tol=1.0e-8,
        )
        or not math.isclose(
            math.fsum(w["cost"] for w in a.weeks), float(a.costs), abs_tol=1.0e-8
        )
    ):
        raise ValueError("Unreconciled positions or expenses")
    return {"summary": s, "weeks": a.weeks, "trades": a.trades, "daily": a.daily}

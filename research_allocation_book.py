"""One spot wallet. Sells settle after the signal, partial exits consume cost basis once."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal as D

import numpy as np

from research_allocation_data import (
    AGE,
    BLOCK,
    CLOSE,
    DAY,
    HOUR,
    WARM,
    WEEK,
    Features,
    Orders,
    Panel,
    Rule,
)
from research_breadth_cash import round_order
from research_network_book import Entry, dispose, trade
from research_relay_cash import Assumption, Cases, summarize
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

ZERO = D(0)
MIN = D(10)
PORTFOLIO = D("1.06")
SINGLE = D("1.08")
PARTIAL = {"trim", "share"}


@dataclass
class Lot:
    symbol: str
    ticket: Entry
    start: int
    signal: int
    entry: int
    raw: D
    left: D
    fills: list[dict] = field(default_factory=list)
    pending: str = ""
    mark: D = ZERO
    current: bool = False
    gross: D = ZERO
    credit: D = ZERO
    basis: D = ZERO

    def sell(
        self, pr: D, raw: D, qty: D, net: D, t: int, signal: int, week: int, reason: str
    ) -> D:
        if (
            qty <= 0
            or qty > self.left
            or t <= self.entry
            or signal <= self.entry
            or pr < 0
            or net < 0
        ):
            raise ValueError("Invalid sale")
        amount = (
            self.ticket.cost - self.basis
            if qty == self.left
            else self.ticket.cost * qty / self.ticket.qty
        )
        self.basis += amount
        self.left -= qty
        self.credit += net
        self.gross += qty * (raw - self.raw)
        self.pending = ""
        self.fills.append(
            {
                "time": t,
                "signal": signal,
                "week": week,
                "reason": reason,
                "raw": float(raw),
                "price": float(pr),
                "qty": float(qty),
                "basis": float(amount),
                "credit": float(net),
                "net": float(net - amount),
            }
        )
        return net - amount

    def receipt(
        self,
        w: int,
        t: int,
        signal: int,
        policy: str,
        reason: str,
        missing: bool,
        final: bool,
    ) -> dict:
        b = self.ticket
        delta = self.credit - b.cost
        if self.left or self.basis != b.cost:
            raise ArithmeticError("Sale left an unsettled basis")
        return {
            "week": self.start,
            "sale_week": w,
            "symbol": self.symbol,
            "code": policy,
            "signal": self.signal,
            "entry": self.entry,
            "exit": t,
            "exit_signal": signal,
            "open": float(self.raw),
            "close": float(self.raw + self.gross / b.qty),
            "buy": float(b.price),
            "sell": math.fsum(v["price"] * v["qty"] for v in self.fills) / float(b.qty),
            "units": float(b.qty),
            "debit": float(b.cost),
            "credit": float(self.credit),
            "gross": float(self.gross),
            "net": float(delta),
            "cost": float(self.gross - delta),
            "lost": missing,
            "terminal": final,
            "reason": reason,
            "fills": self.fills,
        }


@dataclass
class Activity:
    missed: int = 0
    skipped: int = 0
    entries: int = 0
    lost: int = 0
    stale: int = 0
    max_age: int = 0
    sales: int = 0
    halves: int = 0
    changed: D = ZERO
    held: set[int] = field(default_factory=set)


@dataclass
class Wallet:
    cash: D = BUDGET
    costs: D = ZERO
    nav: D = BUDGET
    gross: D = BUDGET
    peak: D = BUDGET
    draw: D = ZERO
    unsafe: bool = False
    positions: dict[int, Lot] = field(default_factory=dict)
    wait: dict[int, int] = field(default_factory=dict)
    sales: list[dict] = field(default_factory=list)
    daily: list[float] = field(default_factory=list)
    weeks: list[dict] = field(default_factory=list)
    max_size: float = 0.0
    unknown_volume: int = 0


def quantities(item: Lot, price: D, part: bool) -> D:
    if not part:
        return item.left
    if price <= 0:
        return ZERO
    units = round_order(item.left / 2, False)
    return units if price * min(units, item.left - units) >= MIN else ZERO


def observe(p: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Carry the latest observed trade only for valuation. Track its age in hours."""
    x = p.bars[:, :, CLOSE]
    n, m = x.shape
    k = np.arange(n)[:, None]
    ix = np.maximum.accumulate(np.where(np.isfinite(x), k, -1), axis=0)
    last = np.maximum(ix, 0)
    marks = x[last, np.arange(m)]
    ages = p.bars[:, :, AGE][last, np.arange(m)] + (k - ix) * 6
    marks[ix < 0] = np.nan
    return marks[WARM:], ages[WARM:]


def value(
    book: Wallet, now: Activity, prices: np.ndarray, ages: np.ndarray, c: Assumption
):
    if book.cash < 0:
        raise ValueError("Borrowed cash")
    book.nav = book.cash
    book.gross = book.cash + book.costs
    book.unsafe = False
    for i, lot in book.positions.items():
        raw = float(prices[i])
        if not math.isfinite(raw):
            raise ValueError("Missing position valuation")
        px, lot.mark = dispose(raw, lot.left, c)
        age = int(ages[i])
        lot.current = age == 0 and px * lot.left >= MIN
        book.unsafe |= not lot.current
        now.stale += int(age > 0)
        now.max_age = max(now.max_age, age)
        book.nav += lot.mark
        book.gross += lot.left * D(str(raw))
    book.peak = max(book.peak, book.nav)
    book.draw = max(book.draw, 1 - book.nav / book.peak)


def ask(
    lot: Lot,
    i: int,
    plan: Orders,
    t: int,
    r: Rule,
    final: bool,
    sunday: bool,
    secure: bool,
    passive: bool,
) -> str:
    if final:
        return "terminal"
    if sunday:
        return "sunday"
    if passive:
        return ""
    if lot.pending and lot.pending not in PARTIAL:
        return lot.pending
    if plan.leave[t, i]:
        return "exit"
    if secure and r.policy == "close":
        return "close"
    if lot.pending:
        return lot.pending
    if (
        secure
        and r.policy == "share"
        and (not lot.fills or lot.fills[-1]["week"] != t // WEEK)
    ):
        return "share"
    if lot.fills:
        return ""
    if r.policy == "trim" and lot.current and lot.mark >= SINGLE * lot.ticket.cost:
        return "trim"
    return ""


def release(
    book: Wallet,
    now: Activity,
    rows: np.ndarray,
    volume: np.ndarray,
    sig: int,
    c: Assumption,
    i: int,
    reason: str,
    policy: str,
    week: int,
    final: bool,
):
    lot = book.positions[i]
    offset = next(
        (k for k in range(c.delay, c.delay + 3) if math.isfinite(rows[i, k - 1])), None
    )
    if offset is None:
        now.missed += 1
        if not final:
            lot.pending = reason
            return
        offset = c.delay + 2
    when = sig + offset * HOUR
    price = float(rows[i, offset - 1])
    px, full = dispose(price, lot.left, c)
    half = reason in PARTIAL
    qty = quantities(lot, px, half)
    if half and not qty:
        now.skipped += 1
        lot.pending = ""
        return
    if px * qty < MIN:
        if not final:
            now.skipped += 1
            lot.pending = reason
            return
        now.lost += 1
        px = full = ZERO
    net = px * qty * (1 - c.fee) if half else full
    raw = D(str(price)) if net else ZERO
    now.changed += lot.sell(px, raw, qty, net, when, sig, week, reason)
    book.cash += net
    book.costs += qty * raw - net
    now.sales += 1
    now.halves += int(half)
    if volume[i] > 0:
        book.max_size = max(book.max_size, float(net) / float(volume[i]))
    elif net:
        book.unknown_volume += 1
    if not lot.left:
        book.sales.append(lot.receipt(week, when, sig, policy, reason, not net, final))
        del book.positions[i]
        book.wait[i] = when + 24 * HOUR


def allocate(
    book: Wallet,
    now: Activity,
    p: Panel,
    volume: np.ndarray,
    queue: tuple[int, ...],
    sig: int,
    t: int,
    c: Assumption,
    places: int,
):
    free = places - len(book.positions)
    if free <= 0 or not queue:
        return
    entry = sig + HOUR * c.delay
    bids = [
        i for i in queue if i not in book.positions and entry >= book.wait.get(i, 0)
    ]
    each = book.cash / free
    for i in bids[:free]:
        quote = float(p.bars[WARM + t, i, c.delay - 1])
        if not math.isfinite(quote):
            now.missed += 1
            continue
        ticket = trade(quote, min(each, book.cash), float(volume[i]), c)
        if ticket is None:
            now.skipped += 1
            continue
        book.cash -= ticket.cost
        book.costs += ticket.cost - D(str(quote)) * ticket.qty
        book.positions[i] = Lot(
            p.symbols[i], ticket, t // WEEK, sig, entry, D(str(quote)), ticket.qty
        )
        now.entries += 1


def play_week(
    p: Panel,
    r: Rule,
    f: Features,
    c: Assumption,
    orders: Orders,
    week: int,
    book: Wallet,
    marks: np.ndarray,
    ages: np.ndarray,
    forced: bool,
    passive: bool,
):
    now = Activity()
    opening = book.nav
    gross = book.gross
    costs = book.costs
    old = len(book.positions)
    previously_bad = book.unsafe
    secured = False
    places = len(p.symbols) if passive else min(r.seats, len(p.symbols))
    for t in range(week * WEEK, (week + 1) * WEEK):
        final = t == p.steps - 1
        sunday = forced and (t + 1) % WEEK == 0
        sig = p.first + t * BLOCK
        secure = bool(
            not passive
            and r.policy in ("share", "close")
            and not secured
            and t % WEEK
            and not previously_bad
            and not book.unsafe
            and opening
            and book.nav >= opening * PORTFOLIO
        )
        secured |= secure
        sell = {
            i: ask(lot, i, orders, t, r, final, sunday, secure, passive)
            for i, lot in book.positions.items()
        }
        if not (final or sunday or secured):
            queue = (
                tuple(
                    i
                    for i in range(len(p.symbols))
                    if p.bars[WARM + t - 1, i, AGE] == 0 and f.turnover[t, i] >= 100_000
                )
                if passive
                else orders.queue[t]
            )
            allocate(book, now, p, f.turnover[t], queue, sig, t, c, places)
        if book.positions:
            now.held.add(t // DAY)
            if len(book.positions) > places:
                raise ArithmeticError("Exceeded available slots")
        for i, reason in sell.items():
            if reason:
                release(
                    book,
                    now,
                    p.bars[WARM + t],
                    f.turnover[t],
                    sig,
                    c,
                    i,
                    reason,
                    r.policy,
                    week,
                    final,
                )
        value(book, now, marks[t], ages[t], c)
        if (t + 1) % DAY == 0:
            book.daily.append(float(book.nav))
    delta = book.nav - opening
    before = book.gross - gross
    unsafe = book.unsafe or previously_bad
    book.weeks.append(
        {
            "start": p.first + week * WEEK * BLOCK,
            "start_nav": float(opening),
            "end_nav": float(book.nav),
            "net": float(delta),
            "gross": float(before),
            "cost": float(before - delta),
            "charged": float(book.costs - costs),
            "entries": now.entries,
            "sales": now.sales,
            "halves": now.halves,
            "skipped": now.skipped,
            "lost": now.lost,
            "missed": now.missed,
            "stale": now.stale,
            "open_start": old,
            "open_end": len(book.positions),
            "exposed": len(now.held),
            "age_max": now.max_age,
            "uncertain": unsafe,
            "secured": secured,
            "realized": float(now.changed),
            "ratio": float(delta / opening) if opening else 0.0,
            "hit": bool(
                opening and not unsafe and not now.lost and delta >= opening * GOAL
            ),
        }
    )


def replay(
    p: Panel,
    r: Rule,
    f: Features,
    case: str,
    orders: Orders,
    forced: bool = False,
    passive: bool = False,
) -> dict:
    if case not in Cases:
        raise ValueError("Unknown costs")
    shape = (p.steps, len(p.symbols))
    if (
        f.turnover.shape != shape
        or orders.leave.shape != shape
        or len(orders.queue) != p.steps
        or any(
            len(set(m)) != len(m)
            or any(type(i) is not int or i < 0 or i >= shape[1] for i in m)
            for m in orders.queue
        )
    ):
        raise ValueError("Mismatched or repeated entries")
    marks, ages = observe(p)
    book = Wallet()
    for week in range(p.steps // WEEK):
        play_week(
            p, r, f, Cases[case], orders, week, book, marks, ages, forced, passive
        )
    trades = sorted(book.sales, key=lambda z: (z["entry"], z["symbol"]))
    weeks = book.weeks
    if (
        book.positions
        or len(trades) != sum(w["entries"] for w in weeks)
        or not math.isclose(
            math.fsum(t["net"] for t in trades), float(book.cash - BUDGET), abs_tol=1e-8
        )
        or not math.isclose(
            math.fsum(w["realized"] for w in weeks),
            float(book.cash - BUDGET),
            abs_tol=1e-8,
        )
        or not math.isclose(
            math.fsum(w["cost"] for w in weeks), float(book.costs), abs_tol=1e-8
        )
    ):
        raise ValueError("Unreconciled wallet")
    s = summarize(weeks, trades, book.daily)
    active = sum(w["exposed"] > 0 for w in weeks)
    s.update(
        active=active,
        idle=len(weeks) - active,
        flat_hits=sum(
            1 for w in weeks if w["hit"] and not (w["open_start"] or w["open_end"])
        ),
        sales=sum(w["sales"] for w in weeks),
        halves=sum(w["halves"] for w in weeks),
        uncertain=sum(w["uncertain"] for w in weeks),
        max_exit_share=book.max_size,
        unknown_volume=book.unknown_volume,
        draw_blocks=float(book.draw),
        secured=sum(w["secured"] for w in weeks),
    )
    return {"summary": s, "weeks": weeks, "trades": trades, "daily": book.daily}

"""Event-driven spot account. No leverage, transfers or real endpoints."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from typing import Any

import numpy as np
import pandas as pd

from pressure_policy import DAY, HORIZON, STEP, UNIT, WEEK, Exposure, Pressure, allocate
from research_pressure_data import DATA_START, END, START, Market
from research_pressure_execution import Costs, Sale
from research_pressure_model import label, proposal

CAPITAL = 1000.0


@dataclass(frozen=True)
class Mode:
    name: str
    costs: Costs = field(default_factory=Costs)
    veto: bool = False
    require_edge: bool = True
    reverse: bool = False


@dataclass
class Position:
    units: int
    remaining: int
    debit: float
    risk: float
    trade: dict


def drawdown(nav: np.ndarray) -> float:
    return float((nav / np.maximum.accumulate(nav) - 1).min() * 100)


class Book:
    def __init__(self, markets: dict[str, Market], mode: Mode, start: int, end: int):
        if (
            end <= start
            or ((end - start) % WEEK and end - start != 5 * DAY)
            or start < DATA_START
            or start % STEP
        ):
            raise ValueError(
                "whole weeks or a separate five-day transfer slice required"
            )
        self.start = start
        self.end = end
        self.offset = (start - DATA_START) // 60
        self.markets = markets
        self.mode = mode
        self.shop = mode.costs
        self.cash = CAPITAL
        self.remaining_day = 0.015 * CAPITAL
        self.stamp = start
        self.nav = np.full((end - start) // 60 + 1, CAPITAL)
        self.used = np.zeros_like(self.nav)
        self.slots = np.zeros(len(self.nav), dtype=np.int16)
        self.held: dict[str, Position] = {}
        self.sales: dict[int, list[tuple[str, Sale]]] = defaultdict(list)
        self.buys: dict[int, list[Pressure]] = defaultdict(list)
        self.queue: list[int] = []
        self.scheduled: set[int] = set()
        self.attempts: list[dict] = []
        self.states: Counter[str] = Counter()
        self.fills: list[dict] = []
        self.trades: list[dict] = []
        self.weeks: list[dict] = []

    @property
    def sale_factor(self):
        return (1 - self.shop.impact) * (1 - self.shop.fee)

    def schedule(self, t: int):
        if t < self.stamp or t > self.end:
            raise ValueError("invalid event time")
        if t not in self.scheduled:
            heappush(self.queue, t)
            self.scheduled.add(t)

    def advance(self, t: int):
        i = (self.stamp - self.start) // 60
        j = (t - self.start) // 60
        if t > self.stamp:
            values = self.nav[i + 1 : j + 1]
            values.fill(self.cash)
            self.slots[i + 1 : j + 1] = len(self.held)
            for asset, p in self.held.items():
                marks = self.markets[asset].minute[self.offset + i : self.offset + j, 3]
                values += marks * (p.remaining / UNIT) * self.sale_factor
            if self.held:
                self.used[i + 1 : j + 1] = 1 - self.cash / values
        self.stamp = t
        if (t - self.start) % DAY == 0:
            self.remaining_day = float(self.nav[j]) * 0.015

    def record(self, idea: Pressure, status: str):
        self.states[status] += 1
        self.attempts.append(
            {
                "stamp": idea.decision_at,
                "asset": idea.pair.split("/")[0],
                "reason": status,
            }
        )

    def propose(self, rows: list, t: int):
        selected = 0
        for row in rows:
            idea = proposal(row)
            if t >= self.end - HORIZON:
                self.record(idea, "study_end")
            elif self.mode.require_edge and not row.admitted:
                self.record(
                    idea,
                    "small_sample"
                    if getattr(row, "days", 0) < 20 or getattr(row, "n", 0) < 30
                    else "no_edge",
                )
            elif self.mode.veto and row.event_risk:
                self.record(idea, "event")
            elif row.asset in self.held:
                self.record(idea, "already_held")
            elif selected >= 2:
                self.record(idea, "wave")
            else:
                selected += 1
                future = t + self.shop.delay * 60
                self.buys[future].append(idea)
                self.schedule(future)

    def buy(self, item: Pressure, wave: int):
        cost = self.shop
        asset = item.pair.split("/")[0]
        if asset in self.held:
            raise ValueError("duplicate order")
        trial = label(item, self.markets[asset], cost, self.end)
        if trial.reason not in ("filled", "open"):
            self.record(item, trial.reason)
            return
        plan = replace(item.idea(), price=trial.price)
        reserved = sum(p.risk * p.remaining / UNIT for p in self.held.values())
        # Current mark for the prior close. Sells and buys already debited use net proceeds.
        j = (self.stamp - DATA_START) // 60
        equity = self.cash + sum(
            p.remaining / UNIT * self.markets[a].minute[j - 1, 3] * self.sale_factor
            for a, p in self.held.items()
        )
        state = Exposure(
            float(equity),
            self.cash,
            self.remaining_day - reserved,
            len(self.held),
            wave,
        )
        qty = allocate(plan, state, cost.fee, cost.impact)
        if qty <= 0:
            self.record(item, "capital_or_risk")
            return
        self.record(item, "bought")
        fee = qty * plan.price * cost.fee
        impact = qty * (plan.price - trial.open_mid)
        debit = plan.price * (1 + cost.fee)
        risk = debit - plan.stop * self.sale_factor
        units = round(qty * UNIT)
        self.cash -= qty * debit
        if self.cash < -1e-8 or qty * risk > state.risk + 1e-8:
            raise ArithmeticError("budget exceeded")
        trade = {
            "asset": asset,
            "stamp": item.decision_at,
            "entry_at": self.stamp,
            "quantity": qty,
            "paid": plan.price,
            "cost": qty * debit,
            "risk": qty * risk,
            "gross": -qty * trial.open_mid,
            "fees": fee,
            "impact": impact,
            "pnl": -qty * debit,
            "exit_at": None,
            "reason": "open",
        }
        self.trades.append(trade)
        self.held[asset] = Position(units, units, debit, risk, trade)
        self.fills.append(
            {
                "asset": asset,
                "stamp": item.decision_at,
                "at": self.stamp,
                "seen_at": item.decision_at,
                "side": "buy",
                "kind": "entry",
                "quantity": qty,
                "price": plan.price,
                "fee": fee,
                "impact": impact,
                "cash": self.cash,
            }
        )
        for leg in trial.sales:
            when = item.decision_at + leg.minute * 60
            self.sales[when].append((asset, leg))
            self.schedule(when)

    def sell(self, asset: str, leg: Sale):
        p = self.held[asset]
        units = p.units // 2 if leg.kind == "tp1" else p.remaining
        if units <= 0 or units > p.remaining:
            raise ArithmeticError("invalid partial quantity")
        p.remaining -= units
        qty = units / UNIT
        proceeds = leg.price * qty
        fee = proceeds * self.shop.fee
        impact = qty * (leg.mid - leg.price)
        t = p.trade
        self.cash += proceeds - fee
        self.remaining_day -= max(0.0, qty * p.debit - (proceeds - fee))
        self.fills.append(
            {
                "asset": asset,
                "stamp": t["stamp"],
                "at": self.stamp,
                "seen_at": t["stamp"] + 60 * leg.trigger,
                "side": "sell",
                "kind": leg.kind,
                "quantity": qty,
                "price": leg.price,
                "fee": fee,
                "impact": impact,
                "cash": self.cash,
            }
        )
        t["gross"] += qty * leg.mid
        t["fees"] += fee
        t["impact"] += impact
        t["pnl"] += proceeds - fee
        if not p.remaining:
            t["exit_at"] = self.stamp
            t["reason"] = leg.kind
            del self.held[asset]

    def finish(self):
        for asset, p in self.held.items():
            # End marks are not synthetic sales.
            mid = float(
                self.markets[asset].minute[(self.end - DATA_START) // 60 - 1, 3]
            )
            value = mid * p.remaining / UNIT
            p.trade["gross"] += value
            p.trade["impact"] += value * self.shop.impact
            p.trade["fees"] += value * (1 - self.shop.impact) * self.shop.fee
            p.trade["pnl"] += value * self.sale_factor
        if abs(CAPITAL + sum(t["pnl"] for t in self.trades) - self.nav[-1]) > 1e-6:
            raise ArithmeticError("unreconciled equity")
        if (
            not np.isfinite(self.nav).all()
            or np.min(self.nav) <= 0
            or (self.used > 1.00000001).any()
        ):
            raise ArithmeticError("invalid NAV")
        if (self.end - self.start) % WEEK:
            # Deliberately omit an incomplete interval from every weekly counter.
            return
        active = Counter((t["stamp"] - self.start) // WEEK for t in self.trades)
        for k, week in enumerate(range(self.start, self.end, WEEK)):
            a = k * (WEEK // 60)
            b = a + WEEK // 60
            nav = self.nav[a : b + 1]
            change = float(nav[-1] - nav[0])
            pct = float(100 * change / nav[0])
            self.weeks.append(
                {
                    "week": week,
                    "start_nav": float(nav[0]),
                    "end_nav": float(nav[-1]),
                    "pnl": change,
                    "return_pct": pct,
                    "initial_pct": 100 * change / CAPITAL,
                    "drawdown_pct": drawdown(nav),
                    "entries": active[k],
                    "open": int(self.slots[b]),
                    "used_pct": float(self.used[a + 1 : b + 1].mean() * 100),
                    "hit": bool(nav[-1] >= 1.05 * nav[0]),
                }
            )


def replay(
    signals: pd.DataFrame,
    markets: dict[str, Market],
    mode: Mode,
    *,
    start: int = START,
    end: int = END,
) -> Book:
    if {"net", "actual6h", "fill_state", "matured", "tp1", "tp2", "stop"}.intersection(
        signals.columns
    ):
        raise ValueError("execution outcomes must never be passed to selection")
    book = Book(markets, mode, start, end)
    cols = [
        "stamp",
        "asset",
        "pressure",
        "distance",
        "turnover",
        "reference",
        "group",
        "eligible",
        "admitted",
        "event_risk",
        "adjusted",
    ]
    cols.extend(x for x in ("n", "days") if x in signals.columns)
    ordered = signals.loc[signals.eligible, cols].copy()
    if (
        ordered.duplicated(["stamp", "asset"]).any()
        or not ordered.stamp.between(start, end - 1).all()
        or (ordered.stamp % STEP != 0).any()
        or not ordered.asset.isin(markets).all()
    ):
        raise ValueError("invalid market grid")
    ordered.sort_values(
        ["stamp", "adjusted", "pressure", "asset"],
        ascending=[True, mode.reverse, mode.reverse, True],
        na_position="last",
        inplace=True,
    )
    waves: dict[int, list[Any]] = defaultdict(list)
    for row in ordered.itertuples():
        waves[int(row[1])].append(row)
    for at in range(start, end + 1, DAY):
        book.schedule(at)
    for at in waves:
        book.schedule(at)
    while book.queue:
        stamp = heappop(book.queue)
        book.advance(stamp)
        if stamp in waves:
            book.propose(waves[stamp], stamp)
        for name, leg in book.sales.pop(stamp, ()):
            book.sell(name, leg)
        for i, plan in enumerate(book.buys.pop(stamp, ())):
            book.buy(plan, i)
    if book.sales or book.buys or len(book.attempts) != len(ordered):
        raise ArithmeticError("unfinished schedule")
    book.finish()
    return book

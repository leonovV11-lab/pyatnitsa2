"""Closed-history spot portfolio with precommitted slots and per-lot cash flows."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from research_launch_day_book import stamp
from research_launch_day_source import DAY
from research_launch_day_trade import BASE, HEAVY
from research_launch_okx_fills import (
    HORIZON,
    SELL_FROM,
    Fill,
    Grid,
    live,
    mark,
    purchase,
    sell,
)
from research_launch_okx_model import HOUR, View
from research_launch_okx_source import START

AMOUNT = 1000.0
POLICIES = ("analog", "stress", "forced", "liquid", "hourly", "carry")


@dataclass
class Position:
    order: int
    sleeve: int
    tick: int
    steps: int
    price: float
    seen: int
    net: float
    spent: float


def agrees(x, y):
    return math.isclose(x, y, abs_tol=1e-7, rel_tol=1e-11)


class Account:
    def __init__(
        self,
        policy: str,
        names: tuple[str, ...],
        grids: tuple[Grid, ...],
        *,
        start: int = START,
    ):
        if (
            policy not in POLICIES
            or len(grids) != len(names)
            or not names
            or tuple(sorted(set(names))) != names
            or start % DAY != START % DAY
        ):
            raise ValueError("bad account definition")
        self.policy = policy
        self.names = names
        self.grids = grids
        self.costs = HEAVY if policy == "stress" else BASE
        self.sleeves = 6 if policy == "hourly" else 1
        self.cash = [AMOUNT / self.sleeves for _ in range(self.sleeves)]
        self.start = self.next = start
        self.closed = False
        self.held: dict[int, Position] = {}
        self.orders: list[dict] = []
        self.fills: list[dict] = []
        self.deals: list[dict] = []
        self.days: list[dict] = []
        self.curve = [AMOUNT]
        self.gross = self.impact = self.fee = self.dust = self.writeoff = (
            self.turnover
        ) = self.realized = 0.0
        self.skipped = self.bought = self.peak = self.stale = self.written = (
            self.won
        ) = 0
        self.prior = self._counts()

    def _counts(self):
        return {
            "gross_paid": self.gross,
            "fee": self.fee,
            "impact": self.impact,
            "dust": self.dust,
            "writeoff": self.writeoff,
            "turnover": self.turnover,
            "realized_change": self.realized,
            "orders": len(self.orders),
            "bought": self.bought,
            "parts": len(self.fills),
            "sales": len(self.deals),
            "skipped": self.skipped,
            "writeoffs": self.written,
            "won": self.won,
        }

    def _plan(self, v: View, desired):
        ids = list(map(int, desired))
        due = (v.tick - self.start) % HORIZON == 0 or self.sleeves == 6
        if (
            len(ids) > 9
            or len(set(ids)) != len(ids)
            or not set(ids) <= set(v.ids)
            or (ids and not due)
        ):
            raise ValueError("foreign, duplicate or unscheduled target")
        sleeve = ((v.tick - self.start) // HOUR) % self.sleeves
        if due and any(x.sleeve == sleeve for x in self.held.values()):
            raise ArithmeticError("funds not yet released")
        balance = self.cash[sleeve]
        orders = []
        for i in ids:
            if i in self.held or len(self.held) + len(orders) >= 16:
                self.skipped += 1
                continue
            reserve = min(balance * 0.1, v.hour[i] * 0.001)
            if reserve + 1e-12 < self.costs.minimum:
                self.skipped += 1
                continue
            orders.append((i, float(reserve)))
        if math.fsum(q for _, q in orders) > balance * 0.90 + 1e-9:
            raise ArithmeticError("unfunded orders")
        return sleeve, balance, orders

    def _record(
        self, i: int, order: int, sleeve: int, end: int, f: Fill, loss: float = 0.0
    ):
        self.gross += f.gross
        self.impact += f.impact
        self.fee += f.fee
        self.dust += f.dust
        self.writeoff += loss
        self.turnover += float(f.gross_steps * self.grids[i].lot) * f.price
        self.cash[sleeve] += f.cash
        if self.cash[sleeve] < -1e-7 or not agrees(
            f.gross - f.impact - f.fee - f.dust - loss, f.cash
        ):
            raise ArithmeticError("fill mismatch or negative cash")
        self.fills.append(
            {
                "policy": self.policy,
                "order": order,
                "sleeve": sleeve,
                "symbol": self.names[i] + "-USDT",
                "end": end,
                "msk": stamp(end),
                **asdict(f),
                "writeoff": loss,
                "balance": self.cash[sleeve],
            }
        )

    def _buy(self, i, reserve, slot, balance, q, end, guard, row):
        f = purchase(self.grids[i], q.price[i], reserve, guard, row, self.costs)
        order = len(self.orders)
        self.orders.append(
            {
                "policy": self.policy,
                "order": order,
                "symbol": self.names[i] + "-USDT",
                "sleeve": slot,
                "tick": q.tick,
                "msk": stamp(q.tick),
                "balance": balance,
                "reserve": reserve,
                "reference": float(q.price[i]),
                "hour": float(q.hour[i]),
                "guard": float(guard[3]) if live(guard) else "",
                "status": f.status,
                "partial": int(f.partial),
                "spent": -f.cash,
                "steps": f.steps,
            }
        )
        if f.steps:
            if i in self.held or -f.cash > reserve + 1e-8:
                raise ArithmeticError("duplicate or unfunded purchase")
            self._record(i, order, slot, end, f)
            self.bought += 1
            self.held[i] = Position(
                order, slot, q.tick, f.steps, float(row[3]), end, f.cash, -f.cash
            )

    def _update(self, i: int, p: Position, row, end: int):
        if live(row):
            p.seen = end
            p.price = float(row[3])
        age = end - p.tick
        self.stale = max(self.stale, end - p.seen)
        if age <= SELL_FROM:
            return
        if age > HORIZON:
            raise ArithmeticError("late exit")
        grid = self.grids[i]
        f = sell(grid, p.steps, row, self.costs)
        if f.steps:
            self._record(i, p.order, p.sleeve, end, f)
            p.steps -= f.steps
            p.net += f.cash
        loss = 0.0
        if age == HORIZON and p.steps:
            self.written += 1
            loss = float(p.steps * grid.lot) * p.price
            x = Fill("writeoff", ref=p.price, steps=p.steps, gross=loss)
            self._record(i, p.order, p.sleeve, end, x, loss)
            p.steps = 0
        if p.steps == 0:
            self.realized += p.net
            self.won += int(p.net > 0.0)
            self.deals.append(
                {
                    "policy": self.policy,
                    "order": p.order,
                    "symbol": self.names[i] + "-USDT",
                    "sleeve": p.sleeve,
                    "signal": p.tick,
                    "entry": p.tick + self.costs.lag + 1,
                    "end": end,
                    "entry_msk": stamp(p.tick + self.costs.lag + 1),
                    "end_msk": stamp(end),
                    "spent": p.spent,
                    "income": p.spent + p.net,
                    "pnl": p.net,
                    "writeoff": loss,
                }
            )
            del self.held[i]

    def _mark(self):
        cash = math.fsum(self.cash)
        value = math.fsum(
            mark(self.grids[i], p.steps, p.price, self.costs)
            for i, p in self.held.items()
        )
        raw = math.fsum(
            float(p.steps * self.grids[i].lot) * p.price for i, p in self.held.items()
        )
        nav = cash + value
        if (
            not 0 < nav < math.inf
            or len(self.held) > 16
            or not agrees(
                nav,
                AMOUNT
                + self.realized
                + math.fsum(p.net for p in self.held.values())
                + value,
            )
            or not agrees(
                nav,
                AMOUNT
                + self.gross
                - self.impact
                - self.fee
                - self.dust
                - self.writeoff
                + value,
            )
        ):
            raise ArithmeticError("invalid account mark")
        self.peak = max(self.peak, len(self.held))
        self.curve.append(nav)
        return cash, value, raw

    def _close_day(self, end: int, cash: float, value: float, raw: float):
        w = np.asarray(self.curve[-DAY - 1 :])
        if len(w) != DAY + 1:
            raise ArithmeticError("partial day")
        start, close = float(w[0]), float(w[-1])
        counts = self._counts()
        change = {k: u - self.prior[k] for k, u in counts.items()}
        self.prior = counts
        prior = self.days[-1] if self.days else {}
        gross = change["gross_paid"] + raw - prior.get("raw", 0.0)
        exit_cost = raw - value
        diff = exit_cost - prior.get("exit_cost", 0.0)
        pnl = close - start
        if not agrees(
            gross
            - change["fee"]
            - change["impact"]
            - change["writeoff"]
            - change["dust"]
            - diff,
            pnl,
        ):
            raise ArithmeticError("unreconciled day")
        self.days.append(
            dict(
                policy=self.policy,
                date=stamp(end - DAY)[:10],
                start=start,
                end=close,
                pnl=pnl,
                fraction=pnl / start,
                hit=int(pnl / start >= 0.05),
                cash=cash,
                raw=raw,
                mark=value,
                open=len(self.held),
                peak_open=self.peak,
                stale_minutes=self.stale * 5,
                exit_cost=exit_cost,
                exit_change=diff,
                gross=gross,
                realized=self.realized,
                unrealized=close - AMOUNT - self.realized,
                high=float(w.max() / start - 1),
                low=float(w.min() / start - 1),
                drawdown=float(np.min(w / np.maximum.accumulate(w) - 1)),
                **change,
            )
        )
        self.peak = len(self.held)
        self.stale = 0

    def step(self, q: View, desired, frame: np.ndarray, *, last: bool = False):
        if (
            self.closed
            or q.tick != self.next
            or q.names != self.names
            or frame.shape != (HOUR, len(q.names), 7)
        ):
            raise ValueError("invalid clock or account state")
        # Nothing from the new hour is visible to the reservations.
        slot, balance, orders = self._plan(q, desired)
        for offset in range(HOUR):
            end = q.tick + offset + 1
            if offset == self.costs.lag:
                for i, reserve in orders:
                    self._buy(
                        i,
                        reserve,
                        slot,
                        balance,
                        q,
                        end,
                        frame[offset - 1, i],
                        frame[offset, i],
                    )
            for i, p in list(self.held.items()):
                self._update(i, p, frame[offset, i], end)
            values = self._mark()
            if not (end - self.start) % DAY:
                self._close_day(end, *values)
        self.next += HOUR
        if last and ((self.next - self.start) % DAY or self.held):
            raise ArithmeticError("positions left over or truncated day")
        self.closed = last

    def summary(self):
        if (
            not self.closed
            or self.held
            or not self.days
            or len(self.deals) != self.bought
        ):
            raise ValueError("open account")
        equity = np.asarray(self.curve)
        returns = np.asarray([z["fraction"] for z in self.days])
        pnl = math.fsum(self.cash) - AMOUNT
        if len(self.curve) != len(self.days) * DAY + 1 or not all(
            agrees(pnl, x)
            for x in [
                self.realized,
                self.gross - self.impact - self.fee - self.dust - self.writeoff,
                math.fsum(z["cash"] for z in self.fills),
                math.fsum(z["pnl"] for z in self.deals),
                math.fsum(z["pnl"] for z in self.days),
                float(np.prod(1 + returns) - 1) * AMOUNT,
            ]
        ):
            raise ArithmeticError("wrong final cash")
        return {
            **self._counts(),
            "days": len(self.days),
            "final": self.curve[-1],
            "pnl": pnl,
            "total": pnl / AMOUNT,
            "gross": self.gross,
            "hit": int((returns >= 0.05).sum()),
            "best": float(returns.max()),
            "worst": float(returns.min()),
            "mean": float(returns.mean()),
            "median": float(np.median(returns)),
            "up": int((returns > 0.0).sum()),
            "flat": int((returns == 0.0).sum()),
            "down": int((returns < 0.0).sum()),
            "empty": sum(z["peak_open"] == z["parts"] == 0 for z in self.days),
            "drawdown": float((equity / np.maximum.accumulate(equity) - 1).min()),
            "peak_open": max(z["peak_open"] for z in self.days),
            "partial": sum(z["partial"] for z in self.orders),
        }

"""One virtual, fully funded account. Event fills are applied at bar ends.

Every order is allocated before seeing its execution window. An unfilled
reservation blocks both a place and the corresponding amount of free cash.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_universe_cash import (
    MINIMUM,
    Fill,
    acquire,
    dispose,
    mark,
    profile,
    threshold,
    traded,
)
from research_launch_universe_features import DAY, HOUR

COSTS = ("fee", "impact", "dust", "gross")
FUNDS = 1000.0


@dataclass
class Holding:
    order: int
    tick: int
    entry: int
    price: float
    left: int
    spent: float
    last: float
    seen: int
    peak: float
    proceeds: float = 0.0
    trigger: int = 0
    reason: str = ""


def streak(bits):
    peak = run = 0
    for x in bits:
        run = run + 1 if x else 0
        peak = max(peak, run)
    return peak


def metrics(days):
    seq = [r for r in days if r["complete"]]
    change = [x["fraction"] for x in seq]
    hit = sum(x["hit"] for x in seq)
    constant = [x["end"] - x["start"] >= 50 for x in seq]
    return {
        "days": len(seq),
        "hit": hit,
        "failed": len(seq) - hit,
        "days_up_50": sum(constant),
        "longest": streak(x["hit"] for x in seq),
        "longest_50": streak(constant),
        "worst": min(change, default=None),
        "best": max(change, default=None),
        "up": sum(x > 0 for x in change),
        "flat": sum(x == 0 for x in change),
        "down": sum(x < 0 for x in change),
    }


class Book:
    def __init__(self, study, policy, names, start, stop, *, decimal_thresholds=False):
        self.decimal_thresholds = decimal_thresholds
        self.c = profile(study, policy)
        require(
            stop - start > HOUR and start % DAY == stamp_origin() and len(names) > 0,
            "invalid clock",
        )
        self.policy = policy
        self.names = names
        self.start = self.clock = start
        self.stop = stop
        self.curve = [FUNDS]
        self.cash = FUNDS
        self.held: dict[int, Holding] = {}
        self.pending: dict[int, int] = {}
        self.guard: dict[int, np.ndarray] = {}
        self.peak = 0
        self.skipped = 0
        self.orders = []
        self.fills = []
        self.deals = []
        self.days = []
        self.open_counts = (0, 0, 0, 0)
        self.zeroed = 0

    def request(self, t, i, reference, hour):
        require(
            t == self.clock
            and 0 <= i < len(self.names)
            and min(reference, hour) > 0
            and math.isfinite(reference + hour),
            "invalid request",
        )
        if t >= self.stop - HOUR or (self.policy == "btc" and self.fills):
            return
        reserved = math.fsum(self.orders[j]["reserve"] for j in self.pending.values())
        amount = min(
            self.c.weight * self.curve[-1],
            self.cash - reserved,
            float(hour) * self.c.cap,
        )
        if (
            i in self.pending
            or i in self.held
            or len(self.pending) + len(self.held) >= self.c.slots
            or amount < MINIMUM
        ):
            self.skipped += 1
            return
        k = len(self.orders)
        self.pending[i] = k
        self.orders.append(
            {
                "order": k,
                "symbol": self.names[i],
                "tick": t,
                "reference": float(reference),
                "reserve": amount,
                "hour": float(hour),
                "nav": self.curve[-1],
                "available": self.cash - reserved,
                "status": "pending",
                "spent": 0.0,
                "steps": 0,
                "partial": 0,
            }
        )
        self.peak = max(self.peak, len(self.pending) + len(self.held))

    def record(self, j, i, end, side, f):
        if abs(f.gross - f.impact - f.fee - f.dust - f.cash) > 1e-8 * max(
            1.0, abs(f.cash)
        ):
            raise ArithmeticError("non-conserving fill")
        self.cash += f.cash
        self.fills.append(
            {
                "order": j,
                "symbol": self.names[i],
                "tick": end,
                "side": side,
                "price": f.price,
                "steps": f.steps,
                "gross_steps": f.gross_steps,
                "cash": f.cash,
                "gross": f.gross,
                "impact": f.impact,
                "fee": f.fee,
                "dust": f.dust,
            }
        )

    def enter(self, t, row):
        for i, j in list(self.pending.items()):
            order = self.orders[j]
            due = order["tick"] + self.c.lag
            if t + 1 == due:
                self.guard[i] = row[i].copy()
            if t < due:
                continue
            require(t == due and i not in self.held, "conflicting order")
            del self.pending[i]
            f = acquire(
                self.c, order["reference"], order["reserve"], self.guard.pop(i), row[i]
            )
            order.update(
                status=f.status, spent=-f.cash, steps=f.steps, partial=int(f.partial)
            )
            if f.status == "bought":
                self.record(j, i, t + 1, "buy", f)
                p = float(row[i, 3])
                self.held[i] = Holding(
                    j, order["tick"], t + 1, f.price, f.steps, -f.cash, p, t + 1, p
                )

    def advance_one(self, t, i, p, row):
        end = t + 1
        live = traded(row)
        if live:
            p.last = float(row[3])
            p.peak = max(p.peak, p.last)
            p.seen = end
        if not p.trigger:
            if end >= self.stop - HOUR:
                p.reason = "end"
            elif end >= p.tick + self.c.lifetime:
                p.reason = "time"
            elif self.c.impulse and live:
                if threshold(p.last, p.price, 97, self.decimal_thresholds):
                    p.reason = "stop"
                elif threshold(p.last, p.peak, 95, self.decimal_thresholds):
                    p.reason = "trail"
            if p.reason:
                p.trigger = end
        if p.trigger and t >= p.trigger + self.c.lag:
            f = dispose(self.c, p.left, row)
            if f.steps:
                p.proceeds += f.cash
                p.left -= f.steps
                self.record(p.order, i, end, "sell", f)
        if p.left and (end == self.stop or end - p.seen >= DAY):
            if end - p.seen >= DAY:
                p.reason = "stale"
            f = Fill("writeoff", steps=p.left, gross_steps=p.left)
            self.record(p.order, i, end, "writeoff", f)
            p.left = 0
            self.zeroed += 1
        if p.left:
            return mark(self.c, p.left, p.last)
        self.deals.append(
            {
                "order": p.order,
                "symbol": self.names[i],
                "tick": p.tick,
                "entry": p.entry,
                "end": end,
                "reason": p.reason,
                "trigger": p.trigger,
                "spent": p.spent,
                "proceeds": p.proceeds,
                "pnl": p.proceeds - p.spent,
            }
        )
        del self.held[i]
        return 0.0

    def advance(self, t, row):
        require(
            self.clock == t and t < self.stop and row.shape == (len(self.names), 6),
            "missing bar",
        )
        self.enter(t, row)
        worth = math.fsum(
            self.advance_one(t, i, p, row[i]) for i, p in list(self.held.items())
        )
        if self.cash + 1e-8 < math.fsum(
            self.orders[j]["reserve"] for j in self.pending.values()
        ):
            raise ArithmeticError("reserved future sales")
        nav = self.cash + worth
        if nav < -1e-8 or not math.isfinite(nav):
            raise ArithmeticError("invalid equity")
        self.curve.append(nav)
        self.clock += 1
        if (self.clock - self.start) % DAY == 0 or self.clock == self.stop:
            self.close_day(worth)

    def close_day(self, worth):
        j, k, m, s = self.open_counts
        day = self.start + len(self.days) * DAY
        midnight = self.curve[day - self.start]
        end = self.curve[-1]
        path = np.asarray(self.curve[day - self.start :])
        complete = self.clock - day == DAY
        fills = self.fills[k:]
        deals = self.deals[m:]
        if midnight <= 0:
            raise ArithmeticError("exhausted mock capital")
        self.days.append(
            {
                "date": stamp(day)[:10],
                "start": midnight,
                "end": end,
                "fraction": end / midnight - 1,
                "hit": int(complete and end >= 1.05 * midnight),
                "complete": int(complete),
                "cash": self.cash,
                "mark": worth,
                "remaining": len(self.held),
                "pending": len(self.pending),
                "orders": len(self.orders) - j,
                "bought": sum(r["side"] == "buy" for r in fills),
                "closed": len(deals),
                "won": sum(r["pnl"] > 0 for r in deals),
                "skipped": self.skipped - s,
                "realized": math.fsum(r["pnl"] for r in deals),
                "purchases": -math.fsum(r["cash"] for r in fills if r["side"] == "buy"),
                "proceeds": math.fsum(r["cash"] for r in fills if r["side"] == "sell"),
                "drawdown": float((path / np.maximum.accumulate(path) - 1).min()),
                **{n: math.fsum(r[n] for r in fills) for n in COSTS},
            }
        )
        self.open_counts = (
            len(self.orders),
            len(self.fills),
            len(self.deals),
            self.skipped,
        )

    def summary(self):
        require(
            not self.held
            and not self.pending
            and not self.guard
            and self.clock == self.stop
            and len(self.curve) == self.stop - self.start + 1,
            "unfinished ledger",
        )
        path = np.asarray(self.curve)
        c = {n: math.fsum(r[n] for r in self.fills) for n in COSTS}
        paid = sum(x["status"] == "bought" for x in self.orders)
        net = math.fsum(r["pnl"] for r in self.deals)
        require(
            paid == len(self.deals)
            and abs(net - (self.cash - FUNDS)) < 1e-6
            and abs(c["gross"] - c["fee"] - c["impact"] - c["dust"] - net) < 1e-6,
            "unexplained total",
        )
        return {
            **metrics(self.days),
            "orders": len(self.orders),
            "bought": paid,
            "won": sum(r["pnl"] > 0 for r in self.deals),
            "closed": len(self.deals),
            "drawdown": float((path / np.maximum.accumulate(path) - 1).min()),
            "peak": self.peak,
            "cash": self.cash,
            "remaining": len(self.held),
            "final": self.curve[-1],
            "net": net,
            "purchases": math.fsum(r["spent"] for r in self.deals),
            "skipped": self.skipped,
            "writeoffs": self.zeroed,
            **c,
        }


def stamp_origin():
    return (-3 * HOUR) % DAY

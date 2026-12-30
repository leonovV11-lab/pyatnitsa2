"""Self-financing asynchronous OKX historical accounts with strict quantity conservation.

Plan only at half-hour edges. One entry bar after the required lag, active
liquidation only after a close signal and the lag. Carry subminimum coin
quantities at zero NAV until a later funded purchase can make them tradable.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from research_launch_adaptive_features import HOUR, STEP, TIME_EXIT, View
from research_launch_adaptive_label import stop_touched
from research_launch_day_book import stamp
from research_launch_day_source import DAY
from research_launch_day_trade import BASE, HEAVY
from research_launch_okx_book import AMOUNT, agrees
from research_launch_okx_fills import Fill, Grid, live, mark, purchase, sell
from research_launch_okx_source import START

POLICIES = ("adaptive", "fixed", "rank", "stress")
MAX_HELD = 8
MAX_NEW = 2


@dataclass
class Position:
    order: int
    decision: int
    entry: int
    steps: int
    spent: float
    net: float
    last: float
    peak: float
    seen: int
    distance: float
    trigger: int = 0
    reason: str = ""


class Book:
    def __init__(
        self,
        policy: str,
        names: tuple[str, ...],
        grids: tuple[Grid, ...],
        start: int,
        stop: int,
    ):
        if (
            policy not in POLICIES
            or not names
            or names != tuple(sorted(set(names)))
            or len(grids) != len(names)
            or start >= stop
            or (stop - start) % DAY
            or start % DAY != START % DAY
        ):
            raise ValueError("bad account, instrument definitions or dates")
        self.policy = policy
        self.costs = HEAVY if policy == "stress" else BASE
        self.names = names
        self.grids = grids
        self.start = self.next = start
        self.stop = stop
        self.cash = AMOUNT
        self.purchases = self.proceeds = 0.0
        self.held: dict[int, Position] = {}
        self.tail: dict[int, int] = {}
        self.units = [0] * len(names)
        self.orders: list[dict] = []
        self.exits: list[dict] = []
        self.fills: list[dict] = []
        self.days: list[dict] = []
        self.deals: list[dict] = []
        self.curve = [AMOUNT]
        self.gross = self.fee = self.impact = self.dust = self.realized = 0.0
        self.bought = self.won = self.skipped = self.peak = self.stale = 0
        self.previous = self.counters()

    def counters(self):
        return {
            "orders": len(self.orders),
            "bought": self.bought,
            "closed": len(self.deals),
            "won": self.won,
            "sold_parts": len(self.fills) - self.bought,
            "purchases": self.purchases,
            "proceeds": self.proceeds,
            "skipped": self.skipped,
            "fee": self.fee,
            "impact": self.impact,
            "dust": self.dust,
            "gross": self.gross,
            "realized": self.realized,
        }

    def plan(self, q: View, est: dict):
        if q.tick >= self.stop - HOUR:
            return []
        ranks = est["all_rank" if self.policy == "rank" else "rank"]
        if (
            ranks.shape != q.ids.shape
            or not np.array_equal(
                np.sort(ranks[ranks > 0]), np.arange(1, np.count_nonzero(ranks) + 1)
            )
            or not np.array_equal(q.ids, np.unique(q.ids))
            or np.any(q.ids < 0)
            or np.any(q.ids >= len(self.names))
        ):
            raise ValueError("invalid rank or market row")
        plans = []
        spare = self.cash
        for j in np.argsort(ranks, kind="stable"):
            if ranks[j] == 0:
                continue
            if len(self.held) + len(plans) >= MAX_HELD or len(plans) >= MAX_NEW:
                break
            i = int(q.ids[j])
            # The tail is not spendable. It still adds to position size.
            # Bound its value by the maximum admissible execution price.
            previous = (
                float(self.tail.get(i, 0) * self.grids[i].lot) * q.price[j] * 1.005
            )
            headroom = min(100.0, 0.1 * self.curve[-1]) - previous
            reserve = float(min(headroom, float(q.limit[j]), spare))
            if i in self.held or reserve < self.costs.minimum:
                self.skipped += 1
                continue
            if not math.isfinite(reserve):
                raise ValueError("invalid budget")
            plans.append((j, reserve, int(ranks[j])))
            spare -= reserve
        if spare < 0:
            raise ArithmeticError("reserved more than cash")
        return plans

    def record(self, i: int, end: int, order: int, f: Fill):
        self.units[i] += f.steps if f.status == "bought" else -f.steps
        if f.status == "sold":
            self.proceeds += f.cash
        else:
            self.purchases -= f.cash
        self.cash += f.cash
        self.gross += f.gross
        self.impact += f.impact
        self.fee += f.fee
        self.dust += f.dust
        if self.cash < -1e-8 or self.units[i] < 0:
            raise ArithmeticError("borrowed capital or oversold inventory")
        self.fills.append(
            {
                "order": order,
                "end": end,
                "at": stamp(end),
                "symbol": self.names[i] + "-USDT",
                **asdict(f),
                "available": self.cash,
            }
        )

    def buy(self, q: View, est: dict, plan, guard, tape, end, funds):
        j, reserve, rank = plan
        i = int(q.ids[j])
        order = len(self.orders)
        f = purchase(
            self.grids[i], float(q.price[j]), reserve, guard[i], tape[i], self.costs
        )
        tail = self.tail.get(i, 0)
        self.orders.append(
            {
                "order": order,
                "tick": q.tick,
                "msk": stamp(q.tick),
                "symbol": self.names[i] + "-USDT",
                "rank": rank,
                "reference": float(q.price[j]),
                "hour": float(q.hour[j]),
                "cap": float(q.limit[j]),
                "cash": funds,
                "nav": self.curve[-(self.costs.lag + 1)],
                "reserve": reserve,
                "trail": float(q.trail[j]),
                "expected": float(est["expected"][j]),
                "p_fill": float(est["p_fill"][j]),
                "p_win": float(est["p_win"][j]),
                "status": f.status,
                "spent": -f.cash,
                "steps": f.steps,
                "prior_tiny": tail,
                "partial": int(f.partial),
            }
        )
        if not f.steps:
            return
        if i in self.held or tail >= self.grids[i].minimum or -f.cash > reserve + 1e-8:
            raise ArithmeticError("invalid purchase")
        self.tail.pop(i, None)
        self.record(i, end, order, f)
        self.bought += 1
        px = float(tape[i, 3])
        self.held[i] = Position(
            order,
            q.tick,
            end,
            f.steps + tail,
            -f.cash,
            f.cash,
            px,
            px,
            end,
            float(q.trail[j]),
        )

        self.peak = max(self.peak, len(self.held))

    def advance(self, i: int, p: Position, z, end: int):
        if live(z):
            p.last = float(z[3])
            p.seen = end
            p.peak = max(p.peak, p.last)
        if not p.trigger:
            if end >= self.stop - HOUR:
                p.reason = "end"
            elif end >= p.decision + TIME_EXIT:
                p.reason = "time"
            elif (
                self.policy != "fixed"
                and live(z)
                and stop_touched(p.last, p.peak, p.distance)
            ):
                p.reason = "trail"
            if p.reason:
                p.trigger = end
                self.exits.append(
                    {
                        "order": p.order,
                        "symbol": self.names[i] + "-USDT",
                        "trigger": end,
                        "msk": stamp(end),
                        "reason": p.reason,
                        "last": p.last,
                        "peak": p.peak,
                        "steps": p.steps,
                        "earliest": end + self.costs.lag + 1,
                    }
                )
        if not p.trigger or end <= p.trigger + self.costs.lag:
            return
        g = self.grids[i]
        f = sell(g, p.steps, z, self.costs)
        if not f.steps:
            return
        self.record(i, end, p.order, f)
        p.steps -= f.steps
        p.net += f.cash
        if p.steps >= g.minimum:
            return
        if p.steps:
            self.tail[i] = p.steps
        self.realized += p.net
        self.won += int(p.net > 0)
        self.deals.append(
            {
                "order": p.order,
                "symbol": self.names[i] + "-USDT",
                "tick": p.decision,
                "entry": p.entry,
                "end": end,
                "entry_msk": stamp(p.entry),
                "end_msk": stamp(end),
                "reason": p.reason,
                "trigger": p.trigger,
                "spent": p.spent,
                "pnl": p.net,
                "left": p.steps,
            }
        )
        del self.held[i]

    def equity(self, end: int):
        unclosed = marked = 0.0
        for i, p in self.held.items():
            if (
                p.steps != self.units[i]
                or i in self.tail
                or p.steps < self.grids[i].minimum
            ):
                raise ArithmeticError("open lot mismatch")
            marked += mark(self.grids[i], p.steps, p.last, self.costs)
            unclosed += p.net
            self.stale = max(self.stale, end - p.seen)
        nav = self.cash + marked
        self.peak = max(self.peak, len(self.held))
        if (
            not 0 < nav < math.inf
            or len(self.held) > MAX_HELD
            or not agrees(self.cash, AMOUNT + self.realized + unclosed)
            or not agrees(
                self.cash, AMOUNT + self.gross - self.impact - self.dust - self.fee
            )
        ):
            raise ArithmeticError("equity or ledger discrepancy")
        self.curve.append(nav)

    def close_day(self, end: int):
        if any(
            n != self.tail.get(i, 0) + (self.held[i].steps if i in self.held else 0)
            for i, n in enumerate(self.units)
        ):
            raise ArithmeticError("unexplained position")
        w = np.asarray(self.curve[-DAY - 1 :])
        current = self.counters()
        diff = {k: v - self.previous[k] for k, v in current.items()}
        self.previous = current
        fraction = self.curve[-1] / self.curve[-DAY - 1] - 1
        self.days.append(
            {
                "date": stamp(end - DAY)[:10],
                "start": self.curve[-DAY - 1],
                "end": self.curve[-1],
                "fraction": fraction,
                "hit": int(fraction >= 0.05),
                "cash": self.cash,
                "mark": self.curve[-1] - self.cash,
                "unrealized": self.curve[-1] - AMOUNT - self.realized,
                "remaining": len(self.held),
                "tiny": len(self.tail),
                "peak_open": self.peak,
                "max_stale": 5 * self.stale,
                "drawdown": float(np.min(w / np.maximum.accumulate(w) - 1)),
                **diff,
            }
        )
        self.peak = len(self.held)
        self.stale = 0

    def step(self, q: View, est: dict, frame: np.ndarray):
        if (
            q.tick != self.next
            or q.names != self.names
            or self.next >= self.stop
            or frame.shape != (STEP, len(self.names), 7)
        ):
            raise ValueError("misaligned or finished history")
        funds = self.cash
        plans = self.plan(q, est)
        for m, z in enumerate(frame):
            end = self.next + 1 + m
            if m == self.costs.lag:
                for plan in plans:
                    self.buy(q, est, plan, frame[m - 1], z, end, funds)
            for i, p in list(self.held.items()):
                self.advance(i, p, z[i], end)
            self.equity(end)
            if (end - self.start) % DAY == 0:
                self.close_day(end)
        self.next += STEP

    def inventory(self):
        return [
            {
                "symbol": self.names[i] + "-USDT",
                "steps": n,
                "qty": float(n * self.grids[i].lot),
                "tiny": int(i in self.tail),
                "order": self.held[i].order if i in self.held else -1,
                "cash_change": self.held[i].net if i in self.held else 0.0,
                "mark": mark(self.grids[i], n, self.held[i].last, self.costs)
                if i in self.held
                else 0.0,
                "last_seen": self.held[i].seen if i in self.held else -1,
            }
            for i, n in enumerate(self.units)
            if n
        ]

    def summary(self):
        if self.next != self.stop or not self.days:
            raise ValueError("unfinished historical account")
        curve = np.array(self.curve)
        ret = np.array([r["fraction"] for r in self.days])
        if (
            len(curve) != self.stop - self.start + 1
            or len(self.days) * DAY != self.stop - self.start
            or self.bought != len(self.deals) + len(self.held)
            or not agrees(self.realized, math.fsum(r["pnl"] for r in self.deals))
            or not agrees(self.cash, AMOUNT + self.proceeds - self.purchases)
            or not agrees(self.cash - AMOUNT, math.fsum(r["cash"] for r in self.fills))
            or not agrees(
                curve[-1], self.cash + math.fsum(r["mark"] for r in self.inventory())
            )
            or not agrees(np.prod(1 + ret) * AMOUNT, curve[-1])
        ):
            raise ArithmeticError("final account mismatch")
        return {
            **self.counters(),
            "days": len(self.days),
            "cash": self.cash,
            "mark": self.curve[-1] - self.cash,
            "remaining": len(self.held),
            "tiny": len(self.tail),
            "final": self.curve[-1],
            "total": self.curve[-1] / AMOUNT - 1,
            "pnl": self.curve[-1] - AMOUNT,
            "hit": int((ret >= 0.05).sum()),
            "up": int((ret > 0).sum()),
            "down": int((ret < 0).sum()),
            "flat": int((ret == 0).sum()),
            "empty": sum(r["peak_open"] == 0 for r in self.days),
            "best": float(ret.max()),
            "worst": float(ret.min()),
            "median": float(np.median(ret)),
            "drawdown": float(np.min(curve / np.maximum.accumulate(curve) - 1)),
            "max_stale": max(r["max_stale"] for r in self.days),
            "peak": max(r["peak_open"] for r in self.days),
            "exit_trail": sum(r["reason"] == "trail" for r in self.exits),
            "exit_end": sum(r["reason"] == "end" for r in self.exits),
            "exit_time": sum(r["reason"] == "time" for r in self.exits),
        }

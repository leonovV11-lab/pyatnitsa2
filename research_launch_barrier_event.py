"""Path outcome and portfolio exits, exclusively on public historical spot data.

A move in price and a realized gain are separate labels. Both the entry bar
and every subsequent active close can trigger a sale after a manual delay.
The timing signal uses no candle high or low.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from research_launch_adaptive_book import Book, Position
from research_launch_adaptive_features import HOUR, LIFE, TIME_EXIT, View
from research_launch_day_trade import BASE, HEAVY
from research_launch_okx_fills import Grid, dec, live, purchase, sell

ARMS = ("main", "candles", "takers", "rank", "stress")
LABELS = (
    "net",
    "fill",
    "event",
    "trigger",
    "last",
    "left",
    "entry_price",
    "spent",
    "change",
)


@dataclass(frozen=True)
class Result:
    net: float = math.nan
    fill: float = math.nan
    event: float = math.nan
    trigger: int = -1
    last: int = -1
    left: int = -1
    entry_price: float = math.nan
    spent: float = math.nan
    change: float = math.nan


def cross(price: float, entry: float):
    if min(price, entry) <= 0 or not math.isfinite(price + entry):
        raise ValueError("bad price")
    r = price / entry
    if abs(r - 1.05) < 1e-13 or abs(r - 0.98) < 1e-13:
        if dec(price) >= dec(entry) * Decimal("1.05"):
            return 1
        return -1 if dec(price) <= dec(entry) * Decimal("0.98") else 0
    return 1 if r >= 1.05 else -1 if r <= 0.98 else 0


def single(g: Grid, reference: float, reserve: float, z: np.ndarray):
    if z.shape != (LIFE, 7):
        raise ValueError("incomplete horizon")
    if not np.isfinite(z).all():
        return Result()
    move = float(z[-1, 3] / reference - 1.0)
    n = BASE.lag
    entry = purchase(g, reference, reserve, z[n - 1], z[n], BASE)
    if not entry.steps:
        return Result(net=0.0, fill=0.0, spent=0.0, change=move)
    current = z[n:TIME_EXIT]
    ratio = current[:, 3] / entry.price
    edge = np.flatnonzero(
        (current[:, 6] > 0) & ((ratio >= 1.05 - 1e-13) | (ratio <= 0.98 + 1e-13))
    )
    event = 0
    signal = TIME_EXIT
    for k in edge:
        row = current[k]
        if live(row):
            event = cross(float(row[3]), entry.price)
            if event:
                signal = n + int(k) + 1
                break
    left = entry.steps
    cash = entry.cash
    last = -1
    for i in range(signal + n, LIFE):
        sale = sell(g, left, z[i], BASE)
        if sale.steps:
            cash += sale.cash
            last = i + 1
            left -= sale.steps
            if left < g.minimum:
                break
    return Result(
        cash / reserve,
        1.0,
        float(event),
        signal,
        last,
        left,
        entry.price,
        -entry.cash,
        move,
    )


class BarrierBook(Book):
    def __init__(
        self,
        arm: str,
        names: tuple[str, ...],
        grids: tuple[Grid, ...],
        start: int,
        stop: int,
    ):
        if arm not in ARMS:
            raise ValueError("unsupported barrier account")
        # Reuse the fixed exit ledger to disable trailing stops. The earlier
        # of a price crossing, time expiry and end-of-run liquidation wins.
        super().__init__("fixed", names, grids, start, stop)
        self.arm = arm
        self.costs = HEAVY if arm == "stress" else BASE

    def plan(self, q: View, est: dict):
        if self.arm == "rank":
            est = {**est, "rank": est["all_rank"]}
        return super().plan(q, est)

    def buy(self, q: View, est: dict, plan, guard, tape, end, funds):
        super().buy(q, est, plan, guard, tape, end, funds)
        r = self.orders[-1]
        r.pop("trail")
        r["p_hit"] = float(est["p_hit"][plan[0]])
        filled = r["status"] == "bought"
        r["entry_price"] = self.fills[-1]["price"] if filled else 0.0
        r["upper"] = r["entry_price"] * 1.05
        r["lower"] = r["entry_price"] * 0.98

    def advance(self, i: int, p: Position, z, end: int):
        if (
            not p.trigger
            and end < self.stop - HOUR
            and end < p.decision + TIME_EXIT
            and live(z)
        ):
            hit = cross(float(z[3]), self.orders[p.order]["entry_price"])
            if hit:
                p.reason = "target" if hit > 0 else "stop"
        super().advance(i, p, z, end)

    def summary(self):
        doc = super().summary()
        doc["exit_target"] = sum(r["reason"] == "target" for r in self.exits)
        doc["exit_stop"] = sum(r["reason"] == "stop" for r in self.exits)
        if doc["exit_trail"] or sum(
            doc["exit_" + k] for k in ("stop", "target", "time", "end")
        ) != len(self.exits):
            raise ArithmeticError("unexplained exit")
        return doc

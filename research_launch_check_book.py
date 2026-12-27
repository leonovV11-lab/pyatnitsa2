"""Independent event replay of a supplied weekly ranking and execution panel.

Only reservations can inspect the ranking. Fill data enter the ledger after
the delay, and quotes are consumed up to (excluding) the next event. Surviving
lots and scalar sale events are the only market data carried across weeks.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from heapq import heappop, heappush
from math import isclose, isfinite

import numpy as np

_WEEK = 7 * 24 * 12
_RESERVE, _SELL, _BUY = range(3)
_POLICIES = {"full", "base", "flow", "swap", "after", "lottery", "ungated", "stress"}


@dataclass
class _Lot:
    quantity: float
    opened: float
    debit: float
    mark: float


class _Replay:
    def __init__(self, length: int, stress: bool):
        self.lag, self.fee, self.impact = (
            (3, 0.004, 0.003) if stress else (1, 0.002, 0.0015)
        )
        self.prefix = "stress_" if stress else ""
        self.credit_factor = (1 - self.impact) * (1 - self.fee)
        self.curve = np.empty(length + 1)
        self.curve[0] = self.cash = self.min_cash = 1000.0
        # Each event is (bar, priority, reservation serial, row or asset, amount).
        self.events: list[tuple[int, int, int, int, float]] = []
        self.lots: dict[int, _Lot] = {}
        self.unlocked: dict[int, int] = {}
        self.skips: Counter[str] = Counter()
        self.trades = self.wins = self.signals = self.stale = 0
        self.fees = self.impact_cost = self.gross = self.exposure = 0.0

    def reserve(self, now, choices, assets, turnover):
        equity = float(self.curve[now])
        available = self.cash - equity * 0.10
        reserved = set()
        for i in choices:
            if len(reserved) == 2:
                break
            if len(self.lots) + len(reserved) == 16:
                self.skips["slots"] += 1
                break
            key = int(assets[i])
            if key in self.lots or key in reserved or self.unlocked.get(key, 0) > now:
                self.skips["held_or_recent"] += 1
                continue
            amount = min(available, equity / 10, float(turnover[i]) / 1000)
            if amount < 10 * (1 + self.fee) or not isfinite(amount):
                self.skips["small"] += 1
                continue
            self.signals += 1
            reserved.add(key)
            available -= amount
            heappush(self.events, (now + self.lag, _BUY, self.signals, int(i), amount))

    def fill(self, now, serial, i, budget, rows):
        delay = int(rows[self.prefix + "entry"][i])
        if delay < 0:
            return
        key = int(rows["asset"][i])
        price = float(rows[self.prefix + "in_price"][i])
        if delay != self.lag or key in self.lots or not isfinite(price) or price <= 0:
            raise ValueError("Invalid entry event")
        unit_cost = price * ((1 + self.impact) * (1 + self.fee))
        quantity = int(budget / unit_cost * 100_000_000) / 100_000_000
        principal = quantity * price
        executed = principal * (1 + self.impact)
        if executed < 10:
            return
        debit = executed * (1 + self.fee)
        if debit > min(budget, self.cash) + 1e-8:
            raise ArithmeticError("Reservation exceeded")
        decision = now - delay
        sale = decision + int(rows[self.prefix + "exit"][i])
        received = float(rows[self.prefix + "out_price"][i])
        if (
            not now < sale < len(self.curve) - 1
            or not isfinite(received)
            or received < 0
        ):
            raise ValueError("Invalid settlement event")
        self.cash -= debit
        self.min_cash = min(self.min_cash, self.cash)
        self.fees += executed * self.fee
        self.impact_cost += principal * self.impact
        self.unlocked[key] = decision + 24 * 12
        self.lots[key] = _Lot(quantity, price, debit, price)
        heappush(self.events, (sale, _SELL, serial, key, received))

    def settle(self, key, price):
        lot = self.lots.pop(key)
        principal = price * lot.quantity
        executed = principal * (1 - self.impact)
        credit = executed * (1 - self.fee)
        self.cash += credit
        self.fees += executed * self.fee
        self.impact_cost += principal * self.impact
        self.gross += principal - lot.quantity * lot.opened
        self.trades += 1
        self.wins += int(credit > lot.debit)
        return credit - lot.debit

    def mark(self, start, stop, columns, quotes):
        """Value constant inventory over the completed interval [start, stop)."""
        history = self.curve[start + 1 : stop + 1]
        if not self.lots:
            history.fill(self.cash)
            return
        history.fill(0)
        offset = start % _WEEK
        for key, lot in self.lots.items():
            column = columns.get(key)
            for j in range(stop - start):
                price = float(quotes[offset + j, column]) if column is not None else 0.0
                if price > 0 and isfinite(price):
                    lot.mark = price
                else:
                    self.stale += 1
                history[j] += lot.quantity * lot.mark * self.credit_factor
        history += self.cash
        self.exposure += float(np.sum(1 - self.cash / history))

    def week(self, start, rows, prices, schedule, phase=0):
        stop = min(start + _WEEK, len(self.curve) - 1)
        columns = {int(k): col for col, k in enumerate(prices["ids"])}
        for tick in range(start + phase, stop, 4 * 12):
            if tick + 25 * 12 < len(self.curve) - 1:
                heappush(self.events, (tick, _RESERVE, 0, 0, 0.0))
        old_signals, old_trades, carried = self.signals, self.trades, len(self.lots)
        cursor, peak, realized = start, 0, 0.0
        while self.events and self.events[0][0] < stop:
            tick, action, serial, key, amount = heappop(self.events)
            if cursor < tick:
                peak = max(peak, len(self.lots))
                self.mark(cursor, tick, columns, prices["marks"])
                cursor = tick
            if action == _RESERVE:
                self.reserve(
                    tick,
                    schedule.get(tick - start, ()),
                    rows["asset"],
                    rows["turnover"],
                )
            elif action == _SELL:
                realized += self.settle(key, amount)
            else:
                self.fill(tick, serial, key, amount, rows)
        self.mark(cursor, stop, columns, prices["marks"])
        values = self.curve[start : stop + 1]
        if not np.isfinite(values).all() or values.min() <= 0 or self.min_cash < 0:
            raise ArithmeticError("Invalid account value")
        closed = self.trades - old_trades
        opening, ending = float(values[0]), float(values[-1])
        gain = ending - opening
        return {
            "begin": opening,
            "end": ending,
            "cash": self.cash,
            "marked": ending - self.cash,
            "positions": len(self.lots),
            "peak": max(peak, len(self.lots)),
            "signals": self.signals - old_signals,
            "purchases": closed + len(self.lots) - carried,
            "closed": closed,
            "realized": realized,
            "mark_change": gain - realized,
            "return": gain / opening,
            "fixed_return": gain / 1000.0,
            "reached": stop - start == _WEEK and ending >= opening * 1.05,
            "fixed_reached": stop - start == _WEEK and gain >= 50.0,
            "drawdown": float(np.min(values / np.maximum.accumulate(values) - 1)),
        }


def audit(
    weeks, first: int, stop: int, name: str, *, phase: int = 0, days: int = 7
) -> dict:
    """Check the supplied ranking in one pass, with time relative to the first week."""
    if first >= stop or name not in _POLICIES or phase not in (0, 6):
        raise ValueError("Invalid policy or empty range")
    if days != 7 and (days != 6 or stop - first != 1):
        raise ValueError("Unsupported fractional week")
    replay = _Replay((stop - first) * 24 * 12 * days, name == "stress")
    weekly = []
    for w, rows, prices, schedule in weeks:
        if w != first + len(weekly) or w >= stop:
            raise ValueError("Unexpected week")
        weekly.append(replay.week(len(weekly) * _WEEK, rows, prices, schedule, phase))
        del rows, prices, schedule
    if first + len(weekly) != stop or replay.lots or replay.events:
        raise ValueError("Incomplete account history")
    costs = replay.fees + replay.impact_cost
    if not isclose(replay.cash, 1000.0 + replay.gross - costs, abs_tol=1e-7):
        raise ArithmeticError("Ledger does not reconcile")
    return {
        "curve": replay.curve,
        "weekly": weekly,
        "target_weeks": sum(row["reached"] for row in weekly),
        "fixed_target_weeks": sum(row["fixed_reached"] for row in weekly),
        "trades": replay.trades,
        "signals": replay.signals,
        "wins": replay.wins,
        "gross": replay.gross,
        "costs": costs,
        "fees": replay.fees,
        "impact": replay.impact_cost,
        "min_cash": replay.min_cash,
        "stale_marks": replay.stale,
        "mean_exposure": replay.exposure / (len(replay.curve) - 1),
        "peak_slots": max(row["peak"] for row in weekly),
        "skips": dict(replay.skips),
    }

"""One causal spot account. Reserve funds in rank order before seeing any fills."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import floor, isclose, isfinite

import numpy as np

from research_crossspot_book import Book, periods
from research_crossspot_signals import DAY, MSK, WEEK
from research_radar_events import BUY, LIMIT, SELL, Observation


@dataclass(slots=True)
class Position:
    signal: Observation
    units: float
    cost: float

    def at(self, t: int):
        x = self.signal.actual
        j = (t - x.entry) // 60 - 1
        if not 0 <= j < len(x.marks):
            raise ValueError("price outside position")
        return self.units * x.marks[j]

    def sale(self):
        x = self.signal.actual
        fees = self.units * (x.buy * 1.0015 + x.sell * 0.9985) * 0.002
        impact = self.units * (x.buy + x.sell) * 0.0015
        gross = self.units * (x.sell - x.buy)
        net = self.units * x.sell * SELL - self.cost
        if not isclose(gross - fees - impact, net, abs_tol=1e-8):
            raise ArithmeticError("fee mismatch")
        return {
            "asset": self.signal.asset,
            "stamp": self.signal.stamp,
            "entry_at": x.entry,
            "exit_at": x.exit,
            "exit": x.state,
            "quantity": self.units,
            "cost": self.cost,
            "buy_mid": x.buy,
            "sell_mid": x.sell,
            "gross": gross,
            "fees": fees,
            "impact": impact,
            "pnl": net,
            "net_pct": 100 * net / self.cost,
        }


def reserve(rows, choices, held, t, free, nav, left, states):
    """No outcome fields are read before all amounts/positions are reserved."""
    common = sum(max(p.cost, p.at(t)) for p in held.values())
    room = min(free, left / 0.05 - common)
    pending = []
    for i in sorted(choices, key=lambda j: rows[j].priority()):
        item = rows[i]
        cap = min(room, 0.2 * nav, 0.003 * nav / 0.05, 0.001 * item.turnover)
        if item.asset in held:
            states[i] = "held"
        elif len(pending) + len(held) >= 16:
            states[i] = "slots"
        elif cap < 10 * 1.002:
            states[i] = "budget"
        else:
            pending.append((i, cap))
            room -= cap
    return pending


def simulate(rows: list[Observation], start: int, end: int, *, gate: bool):
    if (start + MSK) % DAY or end <= start or (end - start) % WEEK:
        raise ValueError("require complete weeks")
    states = [""] * len(rows)
    arrivals = defaultdict(list)
    keys = set()
    for i, v in enumerate(rows):
        key = (v.stamp, v.asset)
        if (
            key in keys
            or not start <= v.stamp < end
            or v.stamp % 60
            or not all(isfinite(a) and a > 0 for a in (v.turnover, v.move, v.reference))
        ):
            raise ValueError("invalid observation")
        keys.add(key)
        if v.stamp + 60 >= end - LIMIT * 60:
            states[i] = "boundary"
        elif gate and not v.forecast.accepted:
            states[i] = (
                "insufficient"
                if v.forecast.count < 30 or v.forecast.days < 20
                else "no_edge"
            )
        else:
            arrivals[v.stamp + 60].append(i)
    n = (end - start) // 60
    nav = np.zeros(n + 1)
    cash = np.zeros(n + 1)
    slots = np.zeros(n + 1, dtype=np.int16)
    held = {}
    trades = []
    buys = []
    free = 1000.0
    limit = 0.0
    peak_shock = 0.0
    for j, t in enumerate(range(start, end + 1, 60)):
        capital = free + sum(p.at(t) for p in held.values())
        nav[j], cash[j], slots[j] = capital, free, len(held)
        if j % 1440 == 0:
            limit = 0.015 * capital
        # No cash, slot or risk allowance from a sale at this opening is recycled.
        orders = (
            reserve(rows, arrivals[t], held, t, free, capital, limit, states)
            if t in arrivals
            else ()
        )
        closing = [s for s, p in held.items() if p.signal.actual.exit == t]
        added = []
        for i, cap in orders:
            v = rows[i]
            x = v.actual
            if not x.entry:
                if x.state not in ("outside", "inactive"):
                    raise ValueError("unexplained missing entry")
                states[i] = x.state
                continue
            if (
                x.entry != t
                or x.exit <= x.entry
                or x.exit > end
                or x.exit % 60
                or len(x.marks) * 60 != x.exit - t
                or x.state not in ("sold", "writeoff")
                or x.buy <= 0
                or x.sell < 0
                or not all(isfinite(m) and m >= 0 for m in (x.buy, x.sell, *x.marks))
                or abs(x.buy / v.reference - 1) > 0.0025 + 1e-12
                or (x.state == "writeoff") != (x.sell == 0)
                or x.exit == end
                and x.sell
            ):
                raise ValueError("invalid execution")
            qty = floor(1e8 * cap / (x.buy * BUY)) / 1e8
            debit = qty * x.buy * BUY
            if qty * x.buy * 1.0015 < 10:
                states[i] = "minimum"
                continue
            if debit > cap + 1e-9:
                raise ArithmeticError("over reservation")
            added.append(Position(v, qty, debit))
            free -= debit
            buys.append(t)
            states[i] = "bought"
        if added:
            common = sum(max(p.cost, p.at(t)) for p in held.values()) + sum(
                p.cost for p in added
            )
            if 0.05 * common > limit + 1e-7 or free < -1e-7:
                raise ArithmeticError("common shock or balance exceeded")
            peak_shock = max(peak_shock, 100 * 0.05 * common / capital)
        for symbol in closing:
            p = held.pop(symbol)
            trade = p.sale()
            free += p.cost + trade["pnl"]
            limit -= max(0.0, -trade["pnl"])
            trades.append(trade)
        for p in added:
            held[p.signal.asset] = p
        if len(held) > 16:
            raise ArithmeticError("too many positions")
    if (
        held
        or len(buys) != len(trades)
        or not all(states)
        or not np.isfinite(nav).all()
        or nav.min() <= 0
        or cash.min() < -1e-7
        or abs(nav[-1] - 1000 - sum(t["pnl"] for t in trades)) > 1e-7
    ):
        raise ArithmeticError("portfolio reconciliation")
    weeks = periods(nav, slots, buys, start, end, WEEK)
    days = periods(nav, slots, buys, start, end, DAY)
    trades.sort(key=lambda t: (t["entry_at"], t["asset"]))
    report = {
        "observations": len(rows),
        "reasons": dict(Counter(states)),
        "entries": len(buys),
        "profitable": sum(t["pnl"] > 0 for t in trades),
        "up": sum(t["gross"] > 0 for t in trades),
        "start": 1000.0,
        "end": float(nav[-1]),
        "net_pct": float((nav[-1] / nav[0] - 1) * 100),
        **{
            k: sum(t[k] for t in trades)
            for k in ("cost", "gross", "fees", "impact", "pnl")
        },
        "drawdown_pct": float(np.min(nav / np.maximum.accumulate(nav) - 1) * 100),
        "weeks": len(weeks),
        "profitable_weeks": sum(w["pnl"] > 0 for w in weeks),
        "target_weeks": sum(w["hit"] for w in weeks),
        "weeks_without_entries": sum(not w["entries"] for w in weeks),
        "best_week_pct": max(w["return_pct"] for w in weeks),
        "worst_week_pct": min(w["return_pct"] for w in weeks),
        "peak_positions": int(slots.max()),
        "peak_common_shock_at_entry_pct": peak_shock,
        "closed_by_gap": sum(t["exit"] == "writeoff" for t in trades),
    }
    return Book(nav, cash, slots, states, trades, days, weeks, report)

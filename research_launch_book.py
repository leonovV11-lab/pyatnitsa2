"""One shared offline account per policy. No private API or exchange client.

At a boundary we first mark inventory on the prior close. Only after sizing
do sales at that open become available as cash. A failed fill consumes one
of the two opportunities for the current tick and never promotes runner-up.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import floor, isclose, isfinite

import numpy as np

from research_launch_model import ARMS, groups
from research_launch_panel import COLUMNS, STEP, WEEK, monday, stamp
from research_launch_paths import REASONS, WINDOW, rates

STARTING_CASH = 1000.0
POLICIES = (*ARMS, "ungated", "lottery", "after", "stress")


def plan(data, predictions, policy, w):
    """Accept only price features, identities and predictions, never labels."""
    if policy not in POLICIES:
        raise ValueError("unknown ranking policy")
    picks = {}
    idx = np.flatnonzero(data["late"] if policy == "after" else data["eligible"])
    for span in groups(data["tick"][idx]):
        selection = idx[span]
        when = int(data["tick"][selection[0]])
        if policy == "lottery":
            rng = np.random.default_rng([617, int(w), when])
            chosen = rng.permutation(selection)
        elif policy == "after":
            return4 = data["features"][selection, COLUMNS.index("r4h")]
            chosen = selection[np.lexsort((data["asset"][selection], -return4))]
        else:
            rank = predictions["rank"][span]
            order = rank.argsort(kind="stable")
            if policy != "ungated":
                order = order[predictions["approved"][span][order]]
            chosen = selection[order]
        if len(chosen):
            picks[when] = chosen.tolist()
    return picks


@dataclass
class Position:
    units: float
    paid: float
    mark: float
    exit_at: int
    sell: float
    why: int
    order: dict


class Account:
    def __init__(
        self, name: str, first: int, stop: int, *, phase: int = 0, days: int = 7
    ):
        if phase not in (0, 6) or name not in POLICIES or first >= stop:
            raise ValueError("invalid policy or dates")
        if days not in (6, 7) or (days != 7 and stop != first + 1):
            raise ValueError("partial periods are standalone")
        self.days = days
        self.stop = stop
        self.phase = phase
        self.name = name
        self.first = first
        self.end = stop * WEEK - (7 - days) * 288
        self.next_week = first
        self.lag = 3 if name == "stress" else 1
        self.fee, self.impact, self.buy, self.sell = rates(self.lag)
        self.cash = self.min_cash = STARTING_CASH
        self.held: dict[int, Position] = {}
        self.last: dict[int, int] = {}
        self.curve = [self.cash]
        self.orders: list[dict] = []
        self.trades: list[dict] = []
        self.weeks: list[dict] = []
        self.reasons: Counter = Counter()
        self.peak_slots = 0
        self.exposure = 0.0
        self.stale_marks = 0

    def value(self):
        return self.cash + sum(p.mark * p.units * self.sell for p in self.held.values())

    def reserve(self, now, choices, asset, turnover):
        # During a reservation there is no access to future opening prices.
        nav = self.value()
        room = min(self.cash, max(0.0, 0.90 * nav - (nav - self.cash)))
        promises = []
        names = set(self.held)
        for index in choices:
            k = int(asset[index])
            if len(promises) >= 2:
                break
            if len(names) >= 16:
                self.reasons["slots"] += 1
                break
            if k in names or now - self.last.get(k, now - 288) < 288:
                self.reasons["held_or_recent"] += 1
                continue
            cap = min(0.10 * nav, 0.001 * float(turnover[index]), room)
            if not isfinite(cap) or cap < 10 * (1 + self.fee):
                self.reasons["small"] += 1
                continue
            promises.append((index, cap))
            names.add(k)
            room -= cap
        if sum(c for _, c in promises) > self.cash + 1e-8:
            raise ArithmeticError("cash already reserved")
        return promises

    def _buy(self, now, i, cap, rows):
        k = int(rows["asset"][i])
        scenario = "stress_" if self.lag == 3 else ""
        date = now - self.lag
        rec = {
            "tick": date,
            "signal": stamp(0, date),
            "asset": str(rows["names"][k]),
            "reference": float(rows["reference"][i]),
            "budget": cap,
            "status": "pending",
        }
        self.orders.append(rec)
        offset = int(rows[scenario + "entry"][i])
        why = int(rows[scenario + "why"][i])
        if offset < 0:
            rec["status"] = REASONS[why]
            return
        if k in self.held or offset != self.lag:
            raise ValueError("duplicate or mistimed purchase")
        price = float(rows[scenario + "in_price"][i])
        units = floor(cap / (price * self.buy) * 1e8) / 1e8
        amount = units * price * self.buy
        if amount / (1 + self.fee) < 10:
            rec["status"] = "small"
            return
        if amount > cap + 1e-8 or self.cash < amount - 1e-8 or units <= 0:
            raise ArithmeticError("invalid spend")
        self.cash -= amount
        self.min_cash = min(self.cash, self.min_cash)
        self.last[k] = date
        rec.update(
            status="bought", units=units, cost=amount, buy=price, entry=stamp(0, now)
        )
        due = date + int(rows[scenario + "exit"][i])
        if not now < due < self.end:
            raise ValueError("order outlives available history")
        self.held[k] = Position(
            units, price, price, due, float(rows[scenario + "out_price"][i]), why, rec
        )
        self.peak_slots = max(self.peak_slots, len(self.held))

    def _sale(self, k, now):
        p = self.held.pop(k)
        proceeds = p.sell * p.units * self.sell
        self.cash += proceeds
        pnl = proceeds - p.order["cost"]
        fees = (
            p.units
            * self.fee
            * (p.paid * (1 + self.impact) + p.sell * (1 - self.impact))
        )
        impact = p.units * self.impact * (p.paid + p.sell)
        gross = p.units * (p.sell - p.paid)
        if not isclose(gross - fees - impact, pnl, abs_tol=1e-8):
            raise ArithmeticError("profit does not reconcile")
        self.trades.append(
            {
                **p.order,
                "exit": stamp(0, now),
                "exit_tick": now,
                "sell": p.sell,
                "why": REASONS[p.why],
                "gross": gross,
                "fees": fees,
                "impact": impact,
                "pnl": pnl,
                "net": pnl / p.order["cost"],
            }
        )

    def advance(self, w: int, rows, prices, schedule):
        if w != self.next_week or w * WEEK >= self.end:
            raise ValueError("weeks must be contiguous")
        before = self.curve[-1]
        start_orders = len(self.orders)
        start_trades = len(self.trades)
        columns = {int(key): idx for idx, key in enumerate(prices["ids"])}
        pending = []
        marks = prices["marks"]
        high = before
        dd = 0.0
        slots = 0
        for t in range(self.days * 288):
            now = w * WEEK + t
            if t % STEP == self.phase and now + WINDOW < self.end:
                pending = self.reserve(
                    now, schedule.get(t, ()), rows["asset"], rows["turnover"]
                )
            for key in [key for key, pos in self.held.items() if pos.exit_at == now]:
                self._sale(key, now)
            if pending and t % STEP == self.phase + self.lag:
                for i, cap in pending:
                    self._buy(now, i, cap, rows)
                pending = []
            for key, pos in self.held.items():
                quote = (
                    float(marks[t, columns[key]]) if key in columns else float("nan")
                )
                if isfinite(quote) and quote > 0:
                    pos.mark = quote
                else:
                    # A prior print is a temporary mark, never a tradable quote.
                    self.stale_marks += 1
            nav = self.value()
            if not isfinite(nav) or nav <= 0 or self.cash < 0 or len(self.held) > 16:
                raise ArithmeticError("invalid account")
            self.curve.append(nav)
            slots = max(slots, len(self.held))
            self.exposure += (nav - self.cash) / nav
            high = max(high, nav)
            dd = min(dd, nav / high - 1)
        if pending or (w + 1 == self.stop and self.held):
            raise ArithmeticError("unresolved capital")
        end = self.curve[-1]
        self.next_week += 1
        signals = self.orders[start_orders:]
        sales = self.trades[start_trades:]
        pnl = sum(tr["pnl"] for tr in sales)
        week = {
            "week": monday(w),
            "begin": before,
            "end": end,
            "cash": self.cash,
            "marked": end - self.cash,
            "positions": len(self.held),
            "peak": slots,
            "signals": len(signals),
            "purchases": sum(o["status"] == "bought" for o in signals),
            "closed": len(sales),
            "realized": pnl,
            "mark_change": end - before - pnl,
            "return": end / before - 1,
            "fixed_return": (end - before) / STARTING_CASH,
            "drawdown": dd,
            "reached": self.days == 7 and end >= 1.05 * before,
            "fixed_reached": self.days == 7 and end - before >= 50.0,
        }
        self.weeks.append(week)
        return week

    def totals(self):
        return account_totals(self)


def account_totals(account):
    """Check cash and compounded returns for any settled historical ledger."""
    if (
        account.next_week != account.stop
        or account.held
        or len(account.curve) != 1 + account.end - account.first * WEEK
    ):
        raise ValueError("incomplete account")
    curve = np.array(account.curve)
    returns = np.array([w["return"] for w in account.weeks])
    costs = {
        k: sum(t[k] for t in account.trades) for k in ("gross", "fees", "impact", "pnl")
    }
    if not isclose(
        account.cash, STARTING_CASH + costs["pnl"], abs_tol=1e-7
    ) or not isclose(
        account.cash, STARTING_CASH * float(np.prod(1 + returns)), abs_tol=1e-7
    ):
        raise ArithmeticError("cash or week mismatch")
    return {
        **costs,
        "weeks": len(account.weeks) if account.days == 7 else 0,
        "final": account.cash,
        "return": account.cash / STARTING_CASH - 1,
        "signals": len(account.orders),
        "trades": len(account.trades),
        "winning_trades": sum(t["pnl"] > 0 for t in account.trades),
        "profitable_weeks": int((returns > 0).sum()) if account.days == 7 else 0,
        "target_weeks": sum(t["reached"] for t in account.weeks),
        "fixed_target_weeks": sum(t["fixed_reached"] for t in account.weeks),
        "empty_weeks": sum(t["purchases"] == 0 for t in account.weeks)
        if account.days == 7
        else 0,
        "flat_weeks": int((returns == 0).sum()) if account.days == 7 else 0,
        "best": float(returns.max()),
        "worst": float(returns.min()),
        "median": float(np.median(returns)),
        "mean": float(returns.mean()),
        "drawdown": float(np.min(curve / np.maximum.accumulate(curve) - 1)),
        "peak_slots": account.peak_slots,
        "min_cash": account.min_cash,
        "mean_exposure": account.exposure / (len(curve) - 1),
        "stale_marks": account.stale_marks,
        "skips": dict(account.reasons),
    }

"""Causal marked portfolio for the separate volume-constrained replay."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import floor, isclose, isfinite

import numpy as np

from research_launch_book import account_totals
from research_launch_panel import WEEK, monday, stamp
from research_launch_paths import BUY, REASONS, SELL

SCALE = 100000000


@dataclass
class Lot:
    order: dict
    left: int
    mark: float
    due: int
    volume: np.ndarray
    price: np.ndarray
    why: str
    income: float = 0.0


class Account:
    """Actual cash is released at bar end. Never reuse partial quantities for new orders."""

    def __init__(self, first, stop):
        if first >= stop:
            raise ValueError("empty interval")
        self.first, self.stop = first, stop
        self.next_week = first
        self.end = stop * WEEK
        self.days = 7
        self.cash = self.min_cash = 1000.0
        self.curve = [self.cash]
        self.held: dict[int, Lot] = {}
        self.last: dict[int, int] = {}
        self.weeks: list[dict] = []
        self.orders: list[dict] = []
        self.trades: list[dict] = []
        self.fills: list[dict] = []
        self.reasons: dict[str, int] = defaultdict(int)
        self.exposure = 0.0
        self.peak_slots = 0
        self.stale_marks = 0

    def value(self):
        return self.cash + sum(
            lot.mark * lot.left / SCALE * SELL for lot in self.held.values()
        )

    def allocate(self, now, choices, asset, turnover, ceiling):
        value = self.value()
        budget = min(self.cash, max(0.0, self.cash - 0.1 * value))
        reserved = []
        used = set(self.held)
        for i in choices:
            if len(reserved) >= 2 or len(used) >= 16:
                break
            key = int(asset[i])
            if key in used or now - self.last.get(key, now - 288) < 288:
                self.reasons["held_or_recent"] += 1
                continue
            amount = min(
                budget, 0.1 * value, 0.001 * float(turnover[i]), float(ceiling[i])
            )
            if amount < 10.02 or not isfinite(amount):
                self.reasons["small"] += 1
                continue
            reserved.append((int(i), amount))
            used.add(key)
            budget -= amount
        return reserved

    def piece(self, order, now, side, q, price, limit):
        units = q / SCALE
        if units <= 0 or units > limit + 1e-12 or not isfinite(price) or price < 0:
            raise ValueError("invalid fill or excessive volume")
        amount = units * price * (-BUY if side == "buy" else SELL)
        self.cash += amount
        self.min_cash = min(self.min_cash, self.cash)
        if self.cash < -1e-8:
            raise ValueError("borrowed cash")
        self.fills.append(
            {
                "id": order["id"],
                "tick": now,
                "settled": stamp(0, now + 1),
                "asset": order["asset"],
                "key": order["key"],
                "side": side,
                "units": units,
                "price": price,
                "limit": limit,
                "amount": amount,
            }
        )

    def enter(self, rows, i, now, amount):
        key = int(rows["asset"][i])
        decision = now - 1
        o = {
            "id": len(self.orders),
            "tick": decision,
            "signal": stamp(0, decision),
            "asset": str(rows["names"][key]),
            "key": key,
            "reference": float(rows["reference"][i]),
            "budget": amount,
            "status": "pending",
            "partial": False,
        }
        self.orders.append(o)
        cap = float(rows["entry_cap"][i])
        price = float(rows["entry_price"][i])
        why = REASONS[int(rows["why"][i])]
        if cap <= 0:
            o["status"] = why
            return
        wanted = floor(amount / (price * BUY) * SCALE)
        q = min(wanted, floor(cap * SCALE))
        if q <= 0:
            o["status"] = "below_step"
            return
        if key in self.held or int(rows["due"][i]) < 3:
            raise ValueError("overlap or invalid sale")
        self.piece(o, now, "buy", q, price, cap)
        cost = -self.fills[-1]["amount"]
        if cost > amount + 1e-8:
            raise ValueError("budget exceeded")
        o.update(
            status="bought",
            units=q / SCALE,
            buy=price,
            entry=stamp(0, now + 1),
            cost=cost,
            partial=q < wanted,
        )
        self.last[key] = decision
        self.held[key] = Lot(
            o,
            q,
            price,
            decision + int(rows["due"][i]),
            rows["sale_cap"][i],
            rows["sale_price"][i],
            why,
        )

    def release(self, key, lot, now):
        idx = now - lot.due
        if idx < 0:
            return
        cap = float(lot.volume[idx])
        q = min(lot.left, floor(cap * SCALE))
        if q > 0:
            price = float(lot.price[idx])
            lot.income += q / SCALE * price
            lot.left -= q
            self.piece(lot.order, now, "sell", q, price, cap)
        if lot.left and idx < 5:
            return
        tail = lot.left / SCALE
        if tail:
            self.piece(lot.order, now, "writeoff", lot.left, 0.0, tail)
        o = lot.order
        paid = o["units"] * o["buy"]
        gross = lot.income - paid
        fees = 0.002 * (paid * 1.0015 + lot.income * 0.9985)
        impact = 0.0015 * (paid + lot.income)
        pnl = lot.income * SELL - o["cost"]
        if not isclose(gross - fees - impact, pnl, abs_tol=1e-9):
            raise ValueError("costs do not reconcile")
        self.trades.append(
            {
                **o,
                "exit_tick": now + 1,
                "exit": stamp(0, now + 1),
                "why": lot.why,
                "unsold": tail,
                "residual_mark": tail * lot.mark * SELL,
                "gross": gross,
                "fees": fees,
                "impact": impact,
                "pnl": pnl,
                "net": pnl / o["cost"],
                "per_budget": pnl / o["budget"],
            }
        )
        del self.held[key]

    def advance(self, w, rows, prices, plan):
        if w != self.next_week or w >= self.stop:
            raise ValueError("out of sequence")
        begin = high = self.curve[-1]
        initial_orders = len(self.orders)
        initial_trades = len(self.trades)
        peak = len(self.held)
        draw = 0.0
        positions = {int(k): i for i, k in enumerate(prices["ids"])}
        ceiling = rows.get("ceiling", np.full(len(rows["tick"]), np.inf))
        pending = []
        for t in range(WEEK):
            now = w * WEEK + t
            if t in plan:
                if pending or t % 48 or any(rows["tick"][k] != t for k in plan[t]):
                    raise ValueError("mismatched schedule")
                pending = self.allocate(
                    now, plan[t], rows["asset"], rows["turnover"], ceiling
                )
            elif pending:
                for i, amount in pending:
                    self.enter(rows, i, now, amount)
                pending = []
            peak = max(peak, len(self.held))
            for key, lot in list(self.held.items()):
                mark = (
                    float(prices["marks"][t, positions[key]])
                    if key in positions
                    else float("nan")
                )
                if isfinite(mark) and mark > 0:
                    lot.mark = mark
                else:
                    self.stale_marks += 1
                self.release(key, lot, now)
            end = self.value()
            if end <= 0 or not isfinite(end) or peak > 16:
                raise ValueError("invalid portfolio")
            self.curve.append(end)
            self.exposure += (end - self.cash) / end
            high = max(high, end)
            draw = min(draw, end / high - 1)
        if pending or (w == self.stop - 1 and self.held):
            raise ValueError("unresolved capital")
        self.next_week += 1
        self.peak_slots = max(self.peak_slots, peak)
        orders = self.orders[initial_orders:]
        trades = self.trades[initial_trades:]
        realized = sum(r["pnl"] for r in trades)
        end = self.curve[-1]
        self.weeks.append(
            {
                "week": monday(w),
                "begin": begin,
                "end": end,
                "cash": self.cash,
                "marked": end - self.cash,
                "positions": len(self.held),
                "peak": peak,
                "signals": len(orders),
                "purchases": sum(o["status"] == "bought" for o in orders),
                "closed": len(trades),
                "realized": realized,
                "mark_change": end - begin - realized,
                "return": end / begin - 1,
                "fixed_return": (end - begin) / 1000,
                "drawdown": draw,
                "reached": end >= 1.05 * begin,
                "fixed_reached": end - begin >= 50.0,
            }
        )

    def totals(self):
        report = account_totals(self)
        return {
            **report,
            "partial": sum(o["partial"] for o in self.orders),
            "writeoffs": sum(t["unsold"] > 0 for t in self.trades),
            "residual_mark": sum(t["residual_mark"] for t in self.trades),
            "spent": sum(t["cost"] for t in self.trades),
            "reserved": sum(o["budget"] for o in self.orders),
        }


def check(account, events):
    """Reconstruct every close and cash balance from the signed, rounded fill journal."""
    journal = defaultdict(list)
    for r in account.fills:
        journal[r["tick"]].append(r)
    held = {}
    balances = defaultdict(float)
    cash = 1000.0
    curve = [cash]
    for w, d in events:
        columns = {int(key): i for i, key in enumerate(d["ids"])}
        for t in range(WEEK):
            for r in journal.pop(w * WEEK + t, ()):
                oid = r["id"]
                key = r["key"]
                amount = r["units"]
                price = r["price"]
                signed = -1 if r["side"] == "buy" else 1
                value = (
                    amount
                    * price
                    * (1 - signed * 0.0015)
                    * (1 - signed * 0.002)
                    * signed
                )
                if (
                    not isclose(value, r["amount"], abs_tol=1e-9)
                    or amount <= 0
                    or amount > r["limit"] + 1e-12
                ):
                    raise ValueError("broken volume or cash movement")
                cash += value
                balances[oid] += value
                if signed < 0:
                    if key in held:
                        raise ValueError("duplicated position")
                    held[key] = [oid, 0, price]
                if key not in held or held[key][0] != oid:
                    raise ValueError("orphan execution")
                held[key][1] -= signed * round(amount * SCALE)
                if held[key][1] < 0:
                    raise ValueError("excess quantities")
                if not held[key][1]:
                    del held[key]
            nav = cash
            for key, pos in held.items():
                if key in columns:
                    q = d["marks"][t, columns[key]]
                    if isfinite(q) and q > 0:
                        pos[2] = float(q)
                nav += pos[1] * pos[2] / SCALE * 0.9985 * 0.998
            curve.append(nav)
    if journal or held or len(balances) != len(account.trades):
        raise ValueError("ledger does not close")
    for tr in account.trades:
        if not isclose(tr["pnl"], balances[tr["id"]], abs_tol=1e-9):
            raise ValueError("inconsistent closed trade")
    np.testing.assert_allclose(curve, account.curve, rtol=0, atol=1e-8)
    return {
        "marks": len(curve),
        "trades": len(balances),
        "max_error": float(np.max(np.abs(np.array(curve) - account.curve))),
    }

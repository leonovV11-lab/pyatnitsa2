"""Offline USDT cash accounting for a broad historical universe without historical exchange lot tables."""

from __future__ import annotations

import math
from collections import defaultdict
from decimal import ROUND_CEILING, ROUND_FLOOR
from decimal import Decimal as D
from itertools import groupby

import numpy as np

from research_breadth_data import BAR, DAY, HISTORY, HOUR, WEEK, C, Frame, Q
from research_breadth_model import SCHEDULES
from research_breadth_search import Orders, Portfolio, Rule
from research_relay_cash import Assumption, Cases, _allocate, summarize
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

MINIMUM = D(10)
ZERO = D(0)


def terms(case: str) -> Assumption:
    if case not in Cases:
        raise ValueError("Invalid scenario")
    return Cases[case]


def round_order(x: D, up: bool) -> D:
    """Four significant digits, a conservative proxy only. Actual increments can differ."""
    if not x.is_finite() or x <= 0:
        raise ValueError("Expected positive value to round")
    return x.quantize(D(1).scaleb(x.adjusted() - 3), rounding=ROUND_CEILING if up else ROUND_FLOOR)


def _sell(raw: D, qty: D, c: Assumption) -> tuple[D, D]:
    if not raw.is_finite() or raw <= 0:
        return ZERO, ZERO
    price = round_order(raw * (1 - c.impact), False)
    if price * qty < MINIMUM:
        return ZERO, ZERO
    return price, price * qty * (1 - c.fee)


def _events(rules: list[Rule], weights: tuple[int, ...], z: Orders, cash: list[D], fee: D):
    entries = []
    for j, r in enumerate(rules):
        if not weights[j]:
            continue
        _, _, ticks = SCHEDULES[r.schedule]
        for t in ticks:
            ids = [int(k) - 1 for k in r.picks(z, t) if k]
            if not ids:
                continue
            if len(set(ids)) != len(ids) or any(
                a < 0 or a >= z.valid.shape[1] or not z.valid[t, a] for a in ids
            ):
                raise ValueError("Invalid choice or duplicate symbol")
            entries.append((t, j, ids))
    for _, block in groupby(sorted(entries), key=lambda e: e[0]):
        now = list(block)
        shares: dict[int, D] = defaultdict(lambda: ZERO)
        for _, j, ids in now:
            if cash[j] / rules[j].size >= MINIMUM * (1 + fee):
                for a in ids:
                    shares[a] += D(weights[j]) / rules[j].size
        for t, j, ids in now:
            yield t, j, ids, shares


class Ledger:
    def __init__(self, portfolio: Portfolio, case: str, *, initial: D = BUDGET):
        if not initial.is_finite() or initial <= 0:
            raise ValueError("Positive budget required")
        self.nav = initial
        self.portfolio = portfolio
        self.rules = [Rule.decode(c) for c in portfolio.members]
        self.case = terms(case)
        self.weeks: list[dict] = []
        self.trades: list[dict] = []
        self.daily: list[float] = []

    def append(self, p: Frame, w: int, z: Orders):
        stamp = p.first + w * WEEK * BAR
        if not 0 <= w < p.weeks or (self.weeks and self.weeks[-1]["start"] + WEEK * BAR != stamp):
            raise ValueError("Nonconsecutive week")
        first = HISTORY + w * WEEK
        c = self.case
        lag = c.delay - 1
        nav = self.nav
        weights = self.portfolio.fractions(*z.regimes)
        cash = _allocate(nav, weights)
        day_marks = [nav] * 7
        missed = skipped = lost = stale = 0
        events = _events(self.rules, weights, z, cash, c.fee)
        used: dict[tuple[int, int], D] = defaultdict(lambda: ZERO)
        trades = []
        until = [stamp - 1] * len(weights)
        for t, j, assets, shares in events:
            if not cash[j]:
                continue
            r = self.rules[j]
            span = SCHEDULES[r.schedule][0]
            signal = stamp + t * BAR
            enter = signal + c.delay * HOUR
            if signal <= until[j]:
                raise ValueError("Position would overlap")
            allocation = cash[j] / r.size
            change = ZERO
            for a in assets:
                raw = D(str(p.x[first + t, a, lag]))
                if not raw.is_finite():
                    missed += 1
                    continue
                q = D(str(p.x[first + t - 1, a, Q]))
                if not q.is_finite() or q < 300000 or allocation < MINIMUM * (1 + c.fee):
                    skipped += 1
                    continue
                limit = q * D(".001")
                fraction = D(weights[j]) / r.size / shares[a]
                spend = min(allocation, limit * fraction, limit - used[t, a])
                if spend < MINIMUM:
                    skipped += 1
                    continue
                buy = round_order(raw * (1 + c.impact), True)
                unit = buy * (1 + c.fee)
                qty = round_order(spend / unit, False)
                debit = qty * unit
                if qty * buy < MINIMUM:
                    skipped += 1
                    continue
                used[t, a] += debit
                if debit > allocation or used[t, a] > limit:
                    raise ValueError("Capital or turnover exceeded")
                sale = p.x[first + t + span, a, lag : lag + 3]
                wait = next((step for step, x in enumerate(sale) if np.isfinite(x)), 2)
                leave = enter + span * BAR + wait * HOUR
                if leave >= stamp + WEEK * BAR:
                    raise ValueError("Cross-week position")
                until[j] = max(until[j], leave)
                out = D(str(sale[wait]))
                sell, credit = _sell(out, qty, c)
                if not credit:
                    lost += 1
                    out = ZERO
                net = credit - debit
                gross = (out - raw) * qty
                change += net
                for d in range(7):
                    boundary = stamp + (d + 1) * DAY * BAR
                    if enter >= boundary:
                        continue
                    if leave < boundary:
                        day_marks[d] += net
                    else:
                        _, value = _sell(D(str(p.x[first + (d + 1) * DAY - 1, a, C])), qty, c)
                        stale += int(not value)
                        day_marks[d] += value - debit
                trades.append(
                    {
                        "week": len(self.weeks),
                        "code": r.code,
                        "symbol": p.names[a],
                        "signal": signal,
                        "entry": enter,
                        "exit": leave,
                        "wait": wait,
                        "units": float(qty),
                        "open": float(raw),
                        "buy": float(buy),
                        "close": float(out),
                        "sell": float(sell),
                        "debit": float(debit),
                        "credit": float(credit),
                        "net": float(net),
                        "gross": float(gross),
                        "cost": float(gross - net),
                        "lost": not credit,
                    }
                )
            # All allocations were taken before any of the proceeds became available.
            cash[j] += change
        after = sum(cash, ZERO)
        net = after - nav
        if (
            min(cash) < 0
            or min(day_marks) < 0
            or not math.isclose(float(day_marks[-1]), float(after), abs_tol=1e-8)
        ):
            raise ValueError("Unsettled week")
        if not math.isclose(math.fsum(t["net"] for t in trades), float(net), abs_tol=1e-8):
            raise ValueError("Portfolio arithmetic failed")
        cost = math.fsum(t["cost"] for t in trades)
        self.weeks.append(
            {
                "start": stamp,
                "start_nav": float(nav),
                "end_nav": float(after),
                "gross": float(net) + cost,
                "cost": cost,
                "net": float(net),
                "ratio": float(net / nav) if nav else 0.0,
                "entries": len(trades),
                "missed": missed,
                "skipped": skipped,
                "lost": lost,
                "stale": stale,
                "hit": bool(nav and not lost and net >= nav * GOAL),
            }
        )
        self.trades.extend(trades)
        self.daily.extend(map(float, day_marks))
        self.nav = after

    def finish(self) -> dict:
        if not self.weeks:
            raise ValueError("No weeks observed")
        summary = summarize(self.weeks, self.trades, self.daily)
        return {
            "weeks": list(self.weeks),
            "trades": list(self.trades),
            "daily": list(self.daily),
            "summary": summary,
        }

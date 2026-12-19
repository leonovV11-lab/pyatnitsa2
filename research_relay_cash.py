"""Strict cash ledger for pre-selected spot rule bundles. Uses local data only."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal as D
from itertools import groupby

import numpy as np

from research_relay_data import HISTORY, HOUR, OPEN, WEEK, C, Panel, Q, consecutive
from research_relay_features import STEP
from research_relay_grid import SCHEDULES, Choices, Rule, calendar
from research_relay_mix import Bundle, order_map
from research_spot_portfolio import BUDGET, Fees, Terms, price
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL


@dataclass(frozen=True)
class Assumption:
    fee: D
    impact: D
    delay: int

    def __post_init__(self):
        if not (0 <= self.fee < 1 and 0 <= self.impact < 1 and self.delay in (1, 2, 3, 4, 5)):
            raise ValueError("Invalid spot fill assumption")

    @property
    def costs(self) -> Fees:
        return Fees(self.fee, self.impact)


Cases = {
    "base": Assumption(D(".002"), D(".0015"), 1),
    "stress": Assumption(D(".004"), D(".003"), 3),
    "cost": Assumption(D(".004"), D(".003"), 1),
    "delay": Assumption(D(".002"), D(".0015"), 3),
    "raw": Assumption(D(0), D(0), 1),
}
ZERO = D(0)


@dataclass(frozen=True)
class Position:
    asset: int
    stamp: int
    raw: D
    fill: D
    units: D
    debit: D


def _sale(raw: D, quantity: D, term: Terms, costs: Fees) -> tuple[D, D]:
    if not raw.is_finite() or raw <= 0:
        return ZERO, ZERO
    px = price(raw, term, costs, False)
    if px * quantity < term.notional:
        return ZERO, ZERO
    return px, px * quantity * (1 - costs.fee)


def _events(
    bundle: Bundle,
    weights: tuple[int, ...],
    plans: dict[int, np.ndarray],
    week: int,
    delay: int,
    names: tuple[str, ...],
    omit: frozenset[str],
):
    events = []
    for j, c in enumerate(bundle.members):
        if not weights[j]:
            continue
        slot = SCHEDULES[Rule.decode(c).schedule]
        for tick, x in zip(calendar(slot), plans[c][week], strict=True):
            if x == 0 or names[int(x) - 1] in omit:
                continue
            order = int(tick) * STEP
            entry = order + delay
            events.append((entry, 1, j, int(x) - 1, order))
            events.append((entry + slot.hold, 0, j, int(x) - 1, order))
    if events and max(e[0] for e in events) >= WEEK:
        raise ValueError("A position would cross Monday")
    events.extend((h, -1, 0, 0, 0) for h in range(24, WEEK + 1, 24))
    return sorted(events)


def _allocate(nav: D, weights: tuple[int, ...]) -> list[D]:
    cash = [nav * w / sum(weights) for w in weights]
    last = max(i for i, w in enumerate(weights) if w)
    cash[last] = nav - sum(cash[:last], ZERO)
    if min(cash) < 0 or sum(cash, ZERO) != nav:
        raise ValueError("Invalid cash split")
    return cash


def replay(
    panels: list[Panel],
    z: Choices,
    bundle: Bundle,
    assumption: Assumption,
    *,
    initial: D = BUDGET,
    omit: frozenset[str] = frozenset(),
    external: dict[tuple[int, str], float] | None = None,
) -> dict:
    """All fractions share a Monday budget. A supplied quote map never falls back to native fills."""
    consecutive(panels)
    if not initial.is_finite() or initial <= 0 or sum(p.weeks for p in panels) != z.picks.shape[1]:
        raise ValueError("Unexpected portfolio seed or calendar")
    costs = assumption.costs
    plans = order_map(z, np.array(bundle.members))
    nav = initial
    daily: list[float] = []
    weeks: list[dict] = []
    trades: list[dict] = []
    for p in panels:
        for local in range(p.weeks):
            week = len(weeks)
            stamp = p.first + local * WEEK * HOUR
            index = HISTORY + local * WEEK
            weights = bundle.fractions(bool(z.gates[1, week, 0]), bool(z.gates[3, week, 0]))
            cash = _allocate(nav, weights)
            book: dict[int, Position] = {}
            limits: dict[tuple[int, int], D] = {}
            missed = skipped = lost = stale = 0
            before = len(trades)
            events = _events(bundle, weights, plans, week, assumption.delay, p.symbols, omit)
            simultaneous: dict[tuple[int, int], int] = {}
            for h, side, j, a, _ in events:
                if side == 1:
                    simultaneous[h, a] = simultaneous.get((h, a), 0) + weights[j]
            for h, side, j, a, signal in events:
                if side < 0:
                    value = sum(cash, ZERO)
                    for held in book.values():
                        raw = D(str(p.x[index + h - 1, held.asset, C]))
                        _, credit = _sale(raw, held.units, p.terms[held.asset], costs)
                        value += credit
                        stale += int(credit == 0)
                    daily.append(float(value))
                    continue
                symbol = p.symbols[a]
                term = p.terms[a]
                now = stamp + h * HOUR
                value_at_open = (
                    p.x[index + h, a, OPEN] if external is None else external.get((now, symbol), float("nan"))
                )
                observation = D(str(value_at_open))
                if side == 1:
                    if j in book:
                        raise ValueError("Overlapping trades on one sleeve")
                    if cash[j] <= 0:
                        continue
                    if not observation.is_finite() or observation <= 0:
                        missed += 1
                        continue
                    previous = D(str(p.x[index + signal - 1, a, Q]))
                    if not previous.is_finite() or previous < D(1000000):
                        skipped += 1
                        continue
                    remaining = limits.setdefault((h, a), previous * D(".001"))
                    buy = price(observation, term, costs, True)
                    unit = buy * (1 + costs.fee)
                    fraction = D(weights[j]) / simultaneous[h, a]
                    cap = min(cash[j], remaining, previous * D(".001") * fraction)
                    units = min(term.maximum * fraction, cap / unit) // term.step * term.step
                    if units < term.minimum or units * buy < term.notional:
                        skipped += 1
                        continue
                    debit = units * unit
                    if debit > cash[j] or debit > remaining:
                        raise ValueError("Budget or turnover exceeded")
                    book[j] = Position(a, now, observation, buy, units, debit)
                    cash[j] -= debit
                    limits[h, a] -= debit
                else:
                    if j not in book:
                        continue
                    pos = book.pop(j)
                    if pos.asset != a or now <= pos.stamp:
                        raise ValueError("Incorrect exit")
                    sell, credit = _sale(observation, pos.units, term, costs)
                    lost += int(credit == 0)
                    cash[j] += credit
                    raw_exit = observation if credit else ZERO
                    gross = (raw_exit - pos.raw) * pos.units
                    net = credit - pos.debit
                    trades.append(
                        {
                            "week": week,
                            "code": bundle.members[j],
                            "symbol": symbol,
                            "signal": stamp + signal * HOUR,
                            "entry": pos.stamp,
                            "exit": now,
                            "units": float(pos.units),
                            "open": float(pos.raw),
                            "buy": float(pos.fill),
                            "close": float(raw_exit),
                            "sell": float(sell),
                            "debit": float(pos.debit),
                            "credit": float(credit),
                            "net": float(net),
                            "gross": float(gross),
                            "cost": float(gross - net),
                            "lost": not credit,
                        }
                    )
            end = sum(cash, ZERO)
            delta = end - nav
            if book or end < 0 or daily[-1] != float(end):
                raise ValueError("Unsettled week")
            changes = trades[before:]
            if not math.isclose(math.fsum(t["net"] for t in changes), float(delta), abs_tol=1e-8):
                raise ValueError("Ledger does not reconcile")
            cost = math.fsum(t["cost"] for t in changes)
            weeks.append(
                {
                    "start": stamp,
                    "start_nav": float(nav),
                    "end_nav": float(end),
                    "net": float(delta),
                    "gross": float(delta) + cost,
                    "cost": cost,
                    "entries": len(changes),
                    "missed": missed,
                    "lost": lost,
                    "skipped": skipped,
                    "stale": stale,
                    "ratio": float(delta / nav) if nav else 0.0,
                    "hit": bool(nav and not lost and delta >= nav * GOAL),
                }
            )
            nav = end
    return {"weeks": weeks, "trades": trades, "daily": daily, "summary": summarize(weeks, trades, daily)}


def summarize(weeks: list[dict], trades: list[dict], daily: list[float]) -> dict:
    initial = weeks[0]["start_nav"]
    factors = sorted(1 + w["ratio"] for w in weeks)
    counts = [w["hit"] for w in weeks]
    runs = [(value, len(list(group))) for value, group in groupby(counts)]
    path = np.array([initial, *daily])
    draw = float(np.max(1.0 - path / np.maximum.accumulate(path)))
    total = daily[-1] / initial - 1.0
    if not math.isclose(math.prod(factors) - 1.0, total, abs_tol=1e-9):
        raise ValueError("Compound result mismatch")
    return dict(
        n=len(weeks),
        total=total,
        adjusted=math.prod(factors[:-2]) - 1.0,
        draw=draw,
        net=daily[-1] - initial,
        end=daily[-1],
        gross=math.fsum(t["gross"] for t in trades),
        cost=math.fsum(t["cost"] for t in trades),
        trades=len(trades),
        hits=sum(counts),
        positive=sum(w["net"] > 0 for w in weeks),
        negative=sum(w["net"] < 0 for w in weeks),
        idle=sum(not w["entries"] for w in weeks),
        active=sum(bool(w["entries"]) for w in weeks),
        wins=sum(t["net"] > 0 for t in trades),
        worst=factors[0] - 1.0,
        best=factors[-1] - 1.0,
        median=float(np.median(factors)) - 1.0,
        geometric=(1 + total) ** (1 / len(weeks)) - 1.0,
        streak=max((n for win, n in runs if win), default=0),
        gap=max((n for win, n in runs if not win), default=0),
        **{k: sum(w[k] for w in weeks) for k in ("skipped", "missed", "lost", "stale")},
    )


def quality(pair: dict) -> tuple:
    summaries = [pair[k]["summary"] for k in ("base", "stress")]
    healthy = all(v["active"] >= 10 and v["draw"] < 0.65 and not v["lost"] for v in summaries)
    robust = min(v["adjusted"] for v in summaries)
    gain = min(v["total"] for v in summaries)
    hits = min(v["hits"] for v in summaries)
    tier = 1 + int(gain > 0) + int(robust > 0) if healthy else 0
    return tier, hits, robust, -max(v["draw"] for v in summaries), gain


def select(period: str, candidates: list[dict]) -> int:
    if period != "validation" or not candidates:
        raise ValueError("Selection requires a nonempty validation panel")
    return max(range(len(candidates)), key=lambda i: quality(candidates[i]))

"""Reprice fixed entry and exit schedules using minute turnover. No exchange client."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal as D
from itertools import pairwise
from pathlib import Path

from research_barrier_data import Series
from research_relay_cash import _sale, summarize
from research_relay_data import Panel
from research_relay_study import digest, write
from research_spot_portfolio import BUDGET, Fees, Terms, price
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

ZERO = D(0)
COSTS = Fees()
DAY = 86400
WEEK = 7 * DAY


@dataclass(frozen=True)
class Curve:
    fraction: D | None
    adverse: bool = False

    def __post_init__(self):
        if self.fraction is not None and (not self.fraction.is_finite() or not 0 < self.fraction <= 1):
            raise ValueError("Invalid minute participation")
        if self.fraction is None and self.adverse:
            raise ValueError("The opening price reference cannot use an execution range")


def assumptions(name: str) -> Curve:
    cases = {
        "first": Curve(None),
        "p01": Curve(D(".01")),
        "p05": Curve(D(".05")),
        "adverse": Curve(D(".05"), True),
    }
    if name not in cases:
        raise ValueError("Unexpected liquidity scenario")
    return cases[name]


@dataclass(frozen=True)
class Candle:
    stamp: int
    opening: D
    high: D
    low: D
    close: D
    volume: D
    quote: D


@dataclass(frozen=True)
class Child:
    stamp: int
    price: D
    raw: D
    units: D
    value: D


def clocked(rows: list, stamp: int) -> list[Candle]:
    if type(stamp) is not int or stamp % 60:
        raise ValueError("Wrong order time")
    prev = stamp - 60
    candles = []
    for t, op, h, low, c, v, q in rows:
        if (
            type(t) is not int
            or t % 60
            or not prev < t < stamp + 3600
            or not all(math.isfinite(x) for x in (op, h, low, c, v, q))
            or not 0 < low <= min(op, c) <= max(op, c) <= h
            or min(v, q) < 0
            or (v == 0) != (q == 0)
            or not low * v - max(0.02, q * 2e-5) <= q <= h * v + max(0.02, q * 2e-5)
        ):
            raise ValueError("Invalid minute candle")
        candles.append(Candle(t, *(D(str(x)) for x in (op, h, low, c, v, q))))
        prev = t
    return candles


def orders(
    candles: list[Candle],
    budget: D,
    term: Terms,
    curve: Curve,
    *,
    buy: bool,
    stamp: int | None = None,
    limit: D | None = None,
) -> list[Child]:
    """Quote budget for a buy, unit budget for a sale. Only the current minute's volume is consumed."""
    if not budget.is_finite() or budget < 0 or (limit is not None and (not limit.is_finite() or limit <= 0)):
        raise ValueError("Invalid ticket size")
    if not candles:
        return []
    start = candles[0].stamp if stamp is None else stamp
    if start % 60 or start > candles[0].stamp:
        raise ValueError("Reversed minute clock")
    window = 6 if curve.fraction is None else (15 if buy else 60)
    fills = []
    left = budget
    for bar in candles:
        if bar.stamp >= start + 60 * window or not left:
            break
        if not bar.volume:
            continue
        raw = bar.opening
        allowed = term.maximum
        if curve.fraction is not None:
            allowed = min(allowed, curve.fraction * bar.volume)
            raw = min(bar.high, max(bar.low, bar.quote / bar.volume))
            if curve.adverse:
                raw = bar.high if buy else bar.low
        px = price(raw, term, COSTS, buy)
        if not px:
            continue
        if limit is not None:
            allowed = min(allowed, limit / px)
        unit = px * (1 + COSTS.fee if buy else 1 - COSTS.fee)
        qty = min(allowed, left / unit if buy else left) // term.step * term.step
        if qty * px < term.notional or qty < term.minimum:
            if curve.fraction is None:
                break
            continue
        amount = qty * unit
        left -= amount if buy else qty
        if left < 0:
            raise ValueError("Budget overrun")
        fills.append(Child(bar.stamp, px, raw, qty, amount))
        if curve.fraction is None:
            break
    return fills


def sell_remaining(fills: list[Child], quantity: D) -> D:
    still = quantity - sum((f.units for f in fills), ZERO)
    if still < 0:
        raise ValueError("Oversold")
    return still


def clockbook(trades: list[dict], quotes: list[dict]) -> dict[tuple[int, str], list[Candle]]:
    result = {}
    intervals: dict[str, list[int]] = defaultdict(list)
    for t in trades:
        if not t["signal"] < t["entry"] < t["exit"]:
            raise ValueError("Invalid signal clock")
        intervals[t["symbol"]].extend([t["entry"], t["exit"]])
    for times in intervals.values():
        stamps = sorted(times)
        if any(b - a < 3600 for a, b in pairwise(stamps)):
            raise ValueError("Overlapping minute tapes")
    for item in quotes:
        tick = item["stamp"], item["symbol"]
        if tick in result:
            raise ValueError("Duplicate quote request")
        result[tick] = clocked(item["rows"], tick[0])
    if set(result) != {(stamp, sym) for sym, stamps in intervals.items() for stamp in stamps}:
        raise ValueError("Quote set does not match the fixed orders")
    return result


def mark(buys: list[Child], sales: list[Child], cut: int, deadline: int, close: D, term: Terms) -> D:
    changes = sum((f.value for f in sales if f.stamp < cut), ZERO) - sum(
        (f.value for f in buys if f.stamp < cut), ZERO
    )
    if cut >= deadline:
        return changes
    units = sum((f.units for f in buys if f.stamp < cut), ZERO) - sum(
        (f.units for f in sales if f.stamp < cut), ZERO
    )
    if units < 0:
        raise ValueError("More sold than purchased")
    return changes + _sale(close, units, term, COSTS)[1]


def market(root: Path, run: Path, venue: str):
    """Check that the fixed schedule still belongs to the preselected rule."""
    from research_barrier_cash import CASES as ok_cases
    from research_barrier_cash import replay as ok_replay
    from research_barrier_data import load as ok_load
    from research_barrier_data import snapshots
    from research_barrier_grid import joined
    from research_barrier_study import frozen_choice as ok_choice
    from research_relay_cash import Cases, replay
    from research_relay_study import frozen_choice, load, manifest, predictions, stage

    info = json.loads((run / "final.json").read_bytes())
    original = info["ledgers"]["base"]
    if info["choice"] != digest(run / "choice.json"):
        raise ValueError("Wrong provenance")
    if venue == "okx":
        winner = ok_choice(root, run)
        if (
            winner.method != "btc"
            or info["bundle"] != winner.describe()
            or info["data"] != snapshots(root, "test")
        ):
            raise ValueError("Expected the locked OKX schedule")
        panels = ok_load(root, "test")
        if ok_replay(panels, joined(panels), winner, ok_cases["base"]) != original:
            raise ValueError("OKX schedule changed")
        return original, panels, {}
    if venue != "binance":
        raise ValueError("Unsupported spot tape")
    selection = frozen_choice(root, run)
    if (
        selection.method != "tilt"
        or info["bundle"] != selection.describe()
        or info["data"] != manifest(root, stage("test"))
    ):
        raise ValueError("Expected a fixed two-sleeve Binance schedule")
    series = load(root, "test")
    if replay(series, predictions(series, [selection]), selection, Cases["base"]) != original:
        raise ValueError("Binance schedule changed")
    return original, series, dict(zip(selection.members, selection.fractions(False, False), strict=True))


def order_limits(p: Series | Panel, asset: int, signal: int) -> tuple[Terms, D, D | None]:
    resolution = 900 if isinstance(p, Series) else 3600
    idx = (signal - p.first) // resolution + 64 * DAY // resolution
    length = 16 if isinstance(p, Series) else 1
    column = 5
    turnover = D(str(math.fsum(p.x[idx - length : idx, asset, column])))
    term = p.terms[asset]
    ceiling = p.max_quote[asset] if isinstance(p, Series) else None
    if term is None or not turnover.is_finite() or turnover < 1_000_000 or signal % resolution:
        raise ValueError("Incorrect prior volume window or trading terms")
    cap = turnover / D(1000)
    return term, cap if ceiling is None else min(ceiling, cap), ceiling


def receipt(ticket: int, buy: bool, f: Child) -> dict:
    return {
        "trade": ticket,
        "buy": buy,
        "stamp": f.stamp,
        "raw": float(f.raw),
        "units": float(f.units),
        "price": float(f.price),
        "value": float(f.value),
    }


def simulate(
    original: dict,
    panels: list[Series] | list[Panel],
    weights: dict[int, int],
    quotes: dict[tuple[int, str], list[Candle]],
    curve: Curve,
) -> dict:
    ordered = defaultdict(list)
    for order in original["trades"]:
        ordered[order["week"]].append(order)
    total = BUDGET
    trades: list[dict] = []
    children: list[dict] = []
    weeks: list[dict] = []
    daily: list[float] = []
    for w, row in enumerate(original["weeks"]):
        start = row["start"]
        p = next(x for x in panels if x.first <= start < x.first + x.weeks * WEEK)
        resolution = 900 if isinstance(p, Series) else 3600
        scheme = weights or {0: 1}
        cash = {code: total * size / sum(scheme.values()) for code, size in scheme.items()}
        end_time = {code: start for code in scheme}
        marks = [total] * 7
        missed = lost = stale = 0
        before = len(trades)
        for t in sorted(ordered[w], key=lambda ticket: ticket["signal"]):
            s = t["symbol"]
            j = t["code"] if weights else 0
            deadline = t["exit"] + 3600
            if end_time[j] > t["signal"] or deadline > start + WEEK:
                raise ValueError("Another trade might reuse unsettled proceeds")
            end_time[j] = deadline
            i = p.symbols.index(s)
            term, cap, limit = order_limits(p, i, t["signal"])
            available = min(cash[j], cap)
            buys = orders(
                quotes[t["entry"], s], available, term, curve, buy=True, stamp=t["entry"], limit=limit
            )
            if not buys:
                missed += 1
                continue
            qty = sum((f.units for f in buys), ZERO)
            debit = sum((f.value for f in buys), ZERO)
            tape = quotes[t["exit"], s]
            sales = orders(tape, qty, term, curve, buy=False, stamp=t["exit"], limit=limit)
            credit = sum((f.value for f in sales), ZERO)
            remaining = sell_remaining(sales, qty)
            if remaining:
                lost += 1
            last = next((x.close for x in reversed(tape) if x.volume), ZERO)
            uncredited = remaining * last
            net = credit - debit
            paid = sum((f.units * f.raw for f in buys), ZERO)
            proceeds = sum((f.units * f.raw for f in sales), ZERO)
            gross = proceeds - paid
            cash[j] += net
            for day in range(7):
                cut = start + (day + 1) * DAY
                if cut <= t["entry"]:
                    continue
                idx = (cut - p.first + 64 * DAY) // resolution - 1
                raw = D(str(p.x[idx, i, 3]))
                if not raw.is_finite() and cut < deadline:
                    stale += 1
                marks[day] += mark(buys, sales, cut, deadline, raw, term)
            children.extend(receipt(len(trades), True, f) for f in buys)
            children.extend(receipt(len(trades), False, f) for f in sales)
            sold = qty - remaining
            trades.append(
                {
                    "week": w,
                    "code": t["code"],
                    "symbol": s,
                    "signal": t["signal"],
                    "entry": buys[0].stamp,
                    "exit": sales[-1].stamp if sales and not remaining else deadline - 60,
                    "planned_entry": t["entry"],
                    "planned_exit": t["exit"],
                    "units": float(qty),
                    "sold": float(sold),
                    "open": float(paid / qty),
                    "close": float(proceeds / sold) if sold else 0.0,
                    "buy": float(debit / (qty * (1 + COSTS.fee))),
                    "sell": float(credit / (sold * (1 - COSTS.fee))) if sold else 0.0,
                    "debit": float(debit),
                    "credit": float(credit),
                    "net": float(net),
                    "gross": float(gross),
                    "cost": float(gross - net),
                    "remaining": float(remaining),
                    "uncredited": float(uncredited),
                    "lost": bool(remaining),
                    "purchases": len(buys),
                    "sales": len(sales),
                    "available": float(available),
                }
            )
        recent = trades[before:]
        end = sum(cash.values(), ZERO)
        change = end - total
        cost = math.fsum(t["cost"] for t in recent)
        if (
            min(cash.values()) < 0
            or min(marks) < D("-1e-14")
            or not math.isclose(math.fsum(t["net"] for t in recent), float(change), abs_tol=1e-8)
            or not math.isclose(float(end), float(marks[-1]), abs_tol=1e-8)
        ):
            raise ValueError("Inconsistent execution book")
        daily.extend(float(max(v, ZERO)) for v in marks)
        weeks.append(
            {
                "start": start,
                "start_nav": float(total),
                "end_nav": float(end),
                "net": float(change),
                "gross": float(change) + cost,
                "cost": cost,
                "entries": len(recent),
                "missed": missed,
                "skipped": 0,
                "lost": lost,
                "stale": stale,
                "ratio": float(change / total) if total else 0.0,
                "hit": bool(total and not lost and change >= GOAL * total),
            }
        )
        total = end
    if len(weeks) != sum(p.weeks for p in panels) or len(trades) + sum(w["missed"] for w in weeks) != len(
        original["trades"]
    ):
        raise ValueError("Incomplete execution study")
    return {
        "weeks": weeks,
        "trades": trades,
        "daily": daily,
        "summary": summarize(weeks, trades, daily),
        "children": children,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("venue", choices=("okx", "binance"))
    for name in ("data", "run", "quotes"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    base, panels, weights = market(args.data, args.run, args.venue)
    quotes = clockbook(base["trades"], json.loads(args.quotes.read_bytes()))
    ledgers = {
        name: simulate(base, panels, weights, quotes, assumptions(name))
        for name in ("first", "p01", "p05", "adverse")
    }
    write(
        args.run / "slices.json",
        {
            "venue": args.venue,
            "source": digest(args.run / "final.json"),
            "code": digest(Path(__file__)),
            "quotes": digest(args.quotes),
            "ledgers": ledgers,
        },
    )


if __name__ == "__main__":
    main()

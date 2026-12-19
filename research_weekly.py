"""Offline weekly spot rotation on UTC four-hour candles. No execution interfaces."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal as D
from itertools import pairwise
from pathlib import Path
from statistics import fmean, median

from market import InstrumentRules, MarketError
from research_pullback import BTC, EXCLUDE, Hour
from research_session import BUDGET, Costs
from weekly_goal import WEEKLY_PROFIT_TARGET as TARGET

BAR = 4 * 3600
WEEK = 42 * BAR
LOOKBACK = 168
ZERO = D(0)
EXCLUDED = EXCLUDE | {"XAUT", "PAXG", "AUDM", "RLUSD", "EUR", "EURC", "GUSD"}


@dataclass(frozen=True)
class Leader:
    symbol: str
    score: float
    price: float
    distance: float
    signal_bar: int = 0
    invalidation: float | None = None


def _validate(bars: Sequence[Hour], start: int, n: int) -> None:
    if len(bars) != n or any(b.start != start + i * BAR for i, b in enumerate(bars)):
        raise ValueError("Expected complete, aligned four-hour bars")


def select(history: Mapping[str, Sequence[Hour]], *, decision: int) -> tuple[list[Leader], bool]:
    """Rank at Monday 03:00 Moscow using only the preceding 28 days of closes."""
    dt = datetime.fromtimestamp(decision, UTC)
    if dt.weekday() != 0 or decision % 86400 or BTC not in history:
        raise ValueError("Expected Monday UTC midnight and BTC")
    liquid = {}
    for symbol, bars in history.items():
        _validate(bars, decision - LOOKBACK * BAR, LOOKBACK)
        if not symbol.endswith("/USDT") or symbol.split("/")[0] in EXCLUDED:
            continue
        volume = sum(b.turnover for b in bars[-42:])
        if volume >= 14_000_000 and all(b.turnover > 0 for b in bars[-42:]):
            liquid[symbol] = volume
    if BTC not in liquid or len(liquid) < 10:
        return [], False
    focus = sorted(liquid, key=lambda s: (-liquid[s], s))[:40]
    btc = history[BTC]
    btc_mean = fmean(b.close for b in btc)
    breadth = sum(history[s][-1].close > history[s][-43].close for s in focus)
    favorable = btc[-1].close > btc_mean and breadth * 2 >= len(focus)
    ideas = []
    for symbol in focus:
        bars = history[symbol]
        price = bars[-1].close
        # Ignore the last 24h when ranking. Reward persistent 21-day moves.
        path = [b.close for b in bars[-133:-6]]
        momentum = math.log(path[-1] / path[0])
        noise = math.sqrt(math.fsum(math.log(b / a) ** 2 for a, b in pairwise(path)))
        if momentum <= 0 or noise <= 0 or price <= bars[-43].close or price > 1.10 * bars[-7].close:
            continue
        atr = fmean(max(b.high, p.close) - min(b.low, p.close)
                    for b, p in zip(bars[-42:], bars[-43:-1], strict=True))
        distance = min(0.12, max(0.06, 3 * atr / price))
        ideas.append(Leader(symbol, momentum / noise, price, distance))
    return sorted(ideas, key=lambda c: (-c.score, c.symbol))[:5], favorable


def _size(idea: Leader, rule: InstrumentRules, prior: Hour, price: float,
          costs: Costs, benchmark: bool, venue: str = "okx") -> tuple[D, D, D]:
    if rule.symbol != idea.symbol or rule.venue != venue or rule.quote != "USDT":
        raise ValueError("Unexpected instrument")
    entry = costs.buy(price, rule.tick_size)
    unit = entry * (1 + costs.fee)
    risk = D(str(idea.distance))
    if not benchmark and abs(entry / D(str(idea.price)) - 1) > D("0.03"):
        raise MarketError("entry_gap")
    stop = costs.sell(float(entry * (1 - risk)), rule.tick_size)
    amount = BUDGET if benchmark else min(BUDGET / 5, BUDGET * D("0.015") * unit / (unit - stop * (1 - costs.fee)))
    size = min(amount / unit, D(str(prior.base_volume)) / 100, D(str(prior.turnover)) / (100 * unit))
    if rule.max_quantity is not None:
        size = min(size, rule.max_quantity)
    if rule.max_notional is not None:
        size = min(size, rule.max_notional / entry)
    entry, size = rule.align_limit(entry, size)
    return entry, size, size * unit


def simulate(ideas: Sequence[Leader], bars: Mapping[str, Sequence[Hour]],
             rules: Mapping[str, InstrumentRules], *, decision: int, stress: bool = False,
             benchmark: bool = False, venue: str = "okx", confirmed_trail: bool = False,
             extra_cost: bool = False, extra_delay: bool = False) -> dict:
    """Fixed weekly principal. One batch, no borrowing or reinvestment within a week."""
    if len(ideas) > 5 or len({i.symbol for i in ideas}) != len(ideas):
        raise ValueError("One basket of at most five distinct assets")
    if benchmark and [i.symbol for i in ideas] != [BTC]:
        raise ValueError("The reference is one BTC position")
    if decision % 86400 or datetime.fromtimestamp(decision, UTC).weekday() != 0:
        raise ValueError("Invalid decision time")
    # All order delays are in whole four-hour bars. Costs supplies only price and fee arithmetic.
    if venue not in {"okx", "binance"}:
        raise ValueError("Unsupported spot market")
    lag = 2 if stress or extra_delay else 1
    costs = Costs(fee=D("0.004"), impact=D("0.003")) if stress or extra_cost else Costs()
    cash = BUDGET
    equity = [BUDGET] * 41
    trades = []
    rejected = Counter()
    for idea in ideas:
        tape = bars[idea.symbol]
        _validate(tape, decision, 42)
        rule = rules[idea.symbol]
        index = idea.signal_bar + lag
        if idea.signal_bar < 0 or index >= 40 or (not benchmark and not 0 < idea.distance < 1):
            raise ValueError("Invalid signal time or stop")
        opening = tape[index]
        # A confirmed order can become stale before manual execution. The
        # opening bar's low is still unknown at the intended purchase price.
        if idea.invalidation is not None:
            if not 0 < idea.invalidation < idea.price:
                raise ValueError("Invalid pre-entry floor")
            waiting = tape[idea.signal_bar:index]
            if opening.open <= idea.invalidation or any(
                b.base_volume > 0 and b.low <= idea.invalidation for b in waiting
            ):
                rejected["invalidated_before_entry"] += 1
                continue
        if not opening.base_volume:
            rejected["no_print"] += 1
            continue
        try:
            buy, qty, paid = _size(idea, rule, tape[index - 1], opening.open, costs, benchmark, venue)
        except MarketError as exc:
            rejected[str(exc)] += 1
            continue
        if not ZERO < paid <= cash:
            raise ValueError("Invalid allocation")
        cash -= paid
        # Index 40 opens at 19:00 MSK on Sunday, closes at 23:00 MSK.
        # Bar 41 straddles the next Moscow week and is never used for PnL.
        due = 40
        reason = "week_end"
        peak = float(buy)
        stop = peak * (1 - idea.distance)
        floor = stop
        sold = None
        proceeds = ZERO
        thin = qty > D(str(opening.base_volume)) / 20
        for i in range(index, 41):
            bar = tape[i]
            if sold is None:
                if i >= due and bar.base_volume > 0:
                    proceeds = qty * costs.sell(bar.open, rule.tick_size) * (1 - costs.fee)
                    thin |= qty > D(str(bar.base_volume)) / 20
                    sold = bar.start
                else:
                    proceeds = qty * costs.sell(bar.close, rule.tick_size) * (1 - costs.fee)
                    if not benchmark and bar.base_volume > 0 and due == 40:
                        # A bar cannot trigger a stop set by its own high.
                        crossed = bar.low <= floor or (bar.close if confirmed_trail else bar.low) <= stop
                        if crossed and i + 1 + lag < 40:
                            due = i + 1 + lag
                            reason = "stop"
                        peak = max(peak, bar.close if confirmed_trail else bar.high)
                        if not confirmed_trail or peak >= float(buy) * (1 + idea.distance):
                            stop = max(stop, peak * (1 - max(0.08, idea.distance)))
            equity[i] += proceeds - paid
        trades.append({"symbol": idea.symbol, "entry": opening.start, "exit": sold, "paid": float(paid),
                       "net": float(proceeds - paid), "reason": reason if sold else "marked", "thin": thin})
    peak_equity = BUDGET
    dd = ZERO
    for value in equity:
        peak_equity = max(peak_equity, value)
        dd = max(dd, (peak_equity - value) / peak_equity)
    net = equity[-1] - BUDGET
    realized = math.fsum(t["net"] for t in trades if t["exit"] is not None)
    assert math.isclose(math.fsum(t["net"] for t in trades), float(net), abs_tol=1e-8)
    assert len(ideas) == len(trades) + rejected.total()
    marks = sum(t["exit"] is None for t in trades)
    thin_count = sum(t["thin"] for t in trades)
    return {"start": decision - 3 * 3600, "ideas": len(ideas), "entries": len(trades), "trades": trades,
            "rejected": dict(rejected), "deployed": float(BUDGET - cash), "net": float(net),
            "return_pct": float(100 * net / BUDGET), "realized": realized, "marks": marks, "thin": thin_count,
            "drawdown_pct": float(100 * dd), "hit": net >= BUDGET * TARGET and not marks and not thin_count}


def summarize(windows: Sequence[dict]) -> dict:
    if not windows or any(row["start"] != windows[0]["start"] + i * WEEK for i, row in enumerate(windows)):
        raise ValueError("Expected nonempty consecutive weeks")
    values = [w["return_pct"] for w in windows]
    if not all(map(math.isfinite, values)):
        raise ValueError("Invalid weekly returns")
    return {"weeks": len(values), "entries": sum(w["entries"] for w in windows),
            "positive": sum(v > 0 for v in values), "empty": sum(w["entries"] == 0 for w in windows),
            "hits": sum(w["hit"] for w in windows), "avg": fmean(values), "median": median(values),
            "best": max(values), "worst": min(values), "drawdown": max(w["drawdown_pct"] for w in windows),
            "marks": sum(w["marks"] for w in windows), "thin": sum(w["thin"] for w in windows)}


def _instrument(record: dict) -> InstrumentRules:
    def limit(name: str) -> D | None:
        value = record.get(name)
        return D(value) if value is not None else None

    rule = InstrumentRules(
        venue=record["venue"], symbol=record["symbol"], native_id=record["native_id"],
        base=record["base"], quote=record["quote"], tick_size=D(record["tick_size"]),
        quantity_step=D(record["quantity_step"]), min_quantity=D(record["min_quantity"]),
        max_quantity=limit("max_quantity"), min_price=limit("min_price"), max_price=limit("max_price"),
        min_notional=limit("min_notional"), max_notional=limit("max_notional"),
    )
    if not all(x.is_finite() and x > ZERO for x in (rule.tick_size, rule.quantity_step, rule.min_quantity)):
        raise ValueError("Invalid spot increments")
    return rule


def load_panel(folder: Path, venue: str = "okx") -> tuple[dict, dict[str, InstrumentRules], dict[str, list[Hour]]]:
    """Load one complete, checksummed spot panel with its venue-specific rules."""
    if venue not in {"okx", "binance"}:
        raise ValueError("Unsupported spot market")
    meta = json.loads((folder / "coverage.json").read_bytes())

    def checked(name: str, key: str) -> dict:
        raw = (folder / "spot" / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["hash"][key]:
            raise ValueError(f"{name} checksum failed")
        return json.loads(raw)

    start, first, end = (meta[k] for k in ("start", "evaluation", "end"))
    if first - start != BAR * LOOKBACK or first >= end or (end - first) % WEEK:
        raise ValueError("Provide 28 days of history and only full weeks")
    rules = {s: _instrument(record) for s, record in checked(f"{venue}-instrument-rules.json", "rules").items()}
    panel = {s: [Hour(*r) for r in rows] for s, rows in checked(f"{venue}-4H.json", "spot").items()}
    if set(panel) != set(rules) or len(panel) != meta["requested"]:
        raise ValueError("Incomplete panel or trading rules")
    for bars in panel.values():
        _validate(bars, start, (end - start) // BAR)
    if any(r.venue != venue or r.symbol != s or r.quote != "USDT" for s, r in rules.items()):
        raise ValueError("Market metadata mismatch")
    return meta, rules, panel


def run_study(folder: Path) -> dict:
    """Replay the same calendar and execution rules for all three portfolios."""
    meta, rules, panel = load_panel(folder)
    start, first, end = (meta[k] for k in ("start", "evaluation", "end"))
    decisions = []
    for now in range(first, end, WEEK):
        i = (now - start) // BAR
        history = {s: rows[i - LOOKBACK:i] for s, rows in panel.items()}
        leaders, favorable = select(history, decision=now)
        benchmark = [Leader(BTC, 0, history[BTC][-1].close, 0)]
        decisions.append((now, {"trend": leaders if favorable else [], "leaders": leaders, "btc": benchmark}))
    models = {}
    for label in ("trend", "leaders", "btc"):
        for stress in (False, True):
            windows = []
            for now, choices in decisions:
                i = (now - start) // BAR
                ideas = choices[label]
                future = {c.symbol: panel[c.symbol][i:i + 42] for c in ideas}
                windows.append(simulate(ideas, future, rules, decision=now,
                                        stress=stress, benchmark=label == "btc"))
            name = label + ("_stress" if stress else "_base")
            models[name] = {"windows": windows, "summary": summarize(windows)}
    return {"target": float(TARGET), "budget": float(BUDGET), "hash": meta["hash"], "models": models}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local snapshot with coverage.json and spot data")
    result = run_study(parser.parse_args().folder)
    json.dump(result, sys.stdout, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()

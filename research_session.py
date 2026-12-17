"""Event-driven spot research. A day or shift owns one fixed, non-leveraged cash budget."""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING
from decimal import Decimal as D
from statistics import fmean

from market import InstrumentRules, MarketError
from research_pullback import HOUR, Setup, correlated

ZERO, ONE = D(0), D(1)
BUDGET = D(1000)
MINUTE = 60


@dataclass(frozen=True)
class Minute:
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover: float

    def __post_init__(self):
        if (not 0 < self.low <= self.open <= self.high < math.inf or not self.low <= self.close <= self.high
                or not 0 <= self.volume < math.inf or not 0 <= self.turnover < math.inf):
            raise ValueError("Invalid minute")


@dataclass(frozen=True)
class Costs:
    fee: D = D("0.002")
    impact: D = D("0.0015")
    delay: int = 60
    participation: D | None = None

    def __post_init__(self):
        if not (ZERO <= self.fee < ONE and ZERO <= self.impact < ONE and self.delay in (60, 120)):
            raise ValueError("Expected bounded execution costs and a minute-aligned delay")
        if self.participation is not None and not ZERO < self.participation <= ONE:
            raise ValueError("Participation must be in (0, 1]")

    def can_fill(self, qty: D, bar: Minute) -> bool:
        # Ex-post liquidity sensitivity only. Size is decided before this bar's
        # volume is known. A failed buy expires, a failed sale stays pending.
        return self.participation is None or qty <= self.participation * D(str(bar.volume))

    def buy(self, px: float, tick: D) -> D:
        return (D(str(px)) * (ONE + self.impact) / tick).to_integral_value(rounding=ROUND_CEILING) * tick

    def sell(self, px: float, tick: D) -> D:
        return (D(str(px)) * (ONE - self.impact) // tick) * tick


@dataclass
class Holding:
    idea: Setup
    at: int
    qty: D
    entry: D
    paid: D
    risk: D
    tick: D
    stop: D
    target: D
    deadline: int
    exit_at: int | None = None
    reason: str = "time"


def enter(idea: Setup, rules: InstrumentRules, before: Minute, price: float, cash: D,
          risk_left: D, costs: Costs, end: int) -> Holding:
    if (rules.venue != "okx" or rules.symbol != idea.symbol or rules.quote != "USDT"
            or idea.time + costs.delay >= end - 120):
        raise MarketError("instrument_or_window")
    tick = rules.tick_size
    entry = costs.buy(price, tick)
    if abs(entry / D(str(idea.reference)) - 1) > D("0.005"):
        raise MarketError("entry_drift")
    stop = D(str(idea.stop)) // tick * tick
    target = D(str(idea.target)) // tick * tick
    unit = entry * (ONE + costs.fee)
    loss = unit - costs.sell(float(stop), tick) * (ONE - costs.fee)
    gain = costs.sell(float(target), tick) * (ONE - costs.fee) - unit
    if not ZERO < stop < entry < target or loss <= 0 or gain < D("1.25") * loss:
        raise MarketError("net_payoff")
    if min(risk_left, cash) <= 0:
        raise MarketError("portfolio_limit")
    # Use only the fully closed minute before the fill. Future volume cannot size a purchase.
    amount = min(cash, BUDGET * D("0.15"), D(str(before.turnover)) * D("0.01"))
    if amount <= 0 or before.volume <= 0:
        raise MarketError("no_prior_liquidity")
    qty = min(amount / unit, D(str(before.volume)) * D("0.01"), min(D("3.5"), risk_left) / loss)
    if rules.max_quantity is not None:
        qty = min(qty, rules.max_quantity)
    if rules.max_notional is not None:
        qty = min(qty, rules.max_notional / target)
    entry, qty = rules.align_limit(entry, qty)
    rules.align_limit(stop, qty)
    rules.align_limit(target, qty)
    return Holding(idea, idea.time + costs.delay, qty, entry, unit * qty, loss * qty,
                   tick, stop, target, min(idea.time + costs.delay + 6 * HOUR, end - 120))


def replay(ideas: Sequence[Setup], minutes: Mapping[str, Mapping[int, Minute]],
           rules: Mapping[str, InstrumentRules], *, start: int, end: int, costs: Costs = Costs()) -> dict:
    if start % HOUR or end - start not in (12 * HOUR, 24 * HOUR):
        raise ValueError("Expected an aligned 12 or 24 hour window")
    agenda = {}
    for c in ideas:
        if c.time % HOUR or not start <= c.time < end or c.time + costs.delay in agenda:
            raise ValueError("Expected one decision per hour within this window")
        agenda[c.time + costs.delay] = c
    positions: dict[str, Holding] = {}
    trades = []
    rejected = Counter()
    cash = peak = equity = BUDGET
    realized_loss = drawdown = ZERO
    peak_count = 0
    deferred_sales = 0
    peak_used = ZERO
    for at in range(start, end, MINUTE):
        if not positions and at not in agenda:
            continue
        if at in agenda:
            idea = agenda[at]
            s = idea.symbol
            # Exits at this timestamp do not supply funds to an entry at the same timestamp.
            try:
                if len(positions) >= 4 or s in positions:
                    raise MarketError("full_or_duplicate")
                if any(correlated(idea, p.idea) for p in positions.values()):
                    raise MarketError("correlated")
                risk = D(15) - realized_loss - sum((p.risk for p in positions.values()), ZERO)
                bar = minutes[s][at]
                if bar.volume <= 0:
                    raise MarketError("no_print")
                p = enter(idea, rules[s], minutes[s][at - MINUTE], bar.open, cash, risk, costs, end)
                if not costs.can_fill(p.qty, bar):
                    raise MarketError("insufficient_fill_volume")
                assert ZERO < p.paid <= cash and ZERO < p.risk <= risk
                cash -= p.paid
                positions[s] = p
                peak_count = max(peak_count, len(positions))
                peak_used = max(peak_used, sum((v.paid for v in positions.values()), ZERO))
            except MarketError as exc:
                rejected[str(exc)] += 1
        equity = cash
        for s, p in tuple(positions.items()):
            bar = minutes[s][at]
            if bar.volume > 0 and at >= min(p.exit_at or p.deadline, p.deadline):
                if not costs.can_fill(p.qty, bar):
                    deferred_sales += 1
                    equity += p.qty * costs.sell(bar.close, p.tick) * (ONE - costs.fee)
                    continue
                sell = costs.sell(bar.open, p.tick)
                income = p.qty * sell * (ONE - costs.fee)
                net = income - p.paid
                cash += income
                equity += income
                realized_loss += max(ZERO, -net)
                opening = minutes[s][p.at]
                trades.append({"symbol": s, "entered": p.at, "closed": at, "quantity": str(p.qty),
                               "buy": str(p.entry), "sell": str(sell), "cost": float(p.paid),
                               "reason": p.reason if p.exit_at and p.exit_at <= p.deadline else "time",
                               "net": float(net), "gross": float(p.qty) * (bar.open - opening.open),
                               "volume_shortfall": float(p.qty) > min(opening.volume, bar.volume)})
                del positions[s]
                continue
            if bar.volume > 0 and p.exit_at is None:
                # The minute is known only after its close. Assume stop first on an ambiguous bar.
                if D(str(bar.low)) <= p.stop:
                    p.reason = "stop"
                elif D(str(bar.high)) >= p.target:
                    p.reason = "target"
                if p.reason != "time":
                    p.exit_at = at + MINUTE + costs.delay
            equity += p.qty * costs.sell(bar.close, p.tick) * (ONE - costs.fee)
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak)
    marks = []
    for s, p in positions.items():
        last = minutes[s][end - MINUTE]
        net = p.qty * costs.sell(last.close, p.tick) * (ONE - costs.fee) - p.paid
        marks.append({"symbol": s, "entered": p.at, "net": float(net), "stale": last.volume == 0})
    realized = math.fsum(t["net"] for t in trades)
    pnl = float(equity - BUDGET)
    assert abs(pnl - realized - sum(m["net"] for m in marks)) < 1e-7
    assert len(ideas) == len(trades) + len(marks) + sum(rejected.values())
    return {"start": start, "end": end, "candidates": len(ideas), "entries": len(trades) + len(marks),
            "trades": trades, "marks": marks, "rejected": dict(rejected), "net": pnl, "realized": realized,
            "return_pct": 100 * pnl / float(BUDGET), "drawdown_pct": float(100 * drawdown),
            "peak_positions": peak_count, "peak_committed": float(peak_used), "deferred_sales": deferred_sales}


def target_record(windows: Sequence[dict], goal_pct: float = 5.0) -> dict:
    """Score one scenario over consecutive dates, including all days with no fills."""
    if not windows or not 0 < goal_pct < math.inf:
        raise ValueError("Supply daily observations and a positive target")
    first = windows[0]["start"]
    duration = windows[0]["end"] - first
    if duration not in (12 * HOUR, 24 * HOUR):
        raise ValueError("Expected 12h or 24h windows")
    hits = realized_hits = supported_hits = empty = 0
    returns = []
    for i, w in enumerate(windows):
        if w["start"] != first + i * 24 * HOUR or w["end"] != w["start"] + duration:
            raise ValueError("Dates must be consecutive with one fixed session per day")
        pct = 100 * w["net"] / float(BUDGET)
        realized_pct = 100 * w["realized"] / float(BUDGET)
        if not math.isfinite(pct) or not math.isfinite(realized_pct):
            raise ValueError("Non-finite return")
        returns.append(pct)
        empty += int(w["entries"] == 0)
        hits += int(pct >= goal_pct)
        realized_hits += int(realized_pct >= goal_pct)
        if (w["entries"] and min(pct, realized_pct) >= goal_pct and not w["marks"]
                and not any(t["volume_shortfall"] for t in w["trades"])):
            supported_hits += 1
    return {"n": len(windows), "goal_pct": goal_pct, "hits": hits, "realized_hits": realized_hits,
            "supported_hits": supported_hits, "empty": empty, "avg": fmean(returns),
            "positive": sum(v > 0 for v in returns), "best": max(returns), "worst": min(returns)}

"""Event-driven weekly paper portfolios. No API clients, keys or notification interfaces."""
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal as D

import numpy as np

from market import InstrumentRules, MarketError
from research_hourly_signals import WEEK_HOURS, Conditions, Drivers, Signal
from research_pullback import BTC, HOUR
from research_session import BUDGET, Costs
from research_weekly import TARGET

ZERO = D(0)
SLOTS = 5


@dataclass(frozen=True)
class Strategy:
    accumulation: bool = True
    continuous: bool = True
    interest: bool = True
    forced: bool = True
    news: bool = True
    dynamic: bool = True
    recycle: bool = True
    expansion: bool = False
    stress: bool = False
    patient: bool = False
    breadth: bool = False
    retest: bool = False
    active: bool = False
    limit: bool = False


FULL = Strategy()
RAW = Strategy(accumulation=False, interest=False, forced=False, news=False, dynamic=False, recycle=False)
CASES = {
    "monday": replace(RAW, continuous=False),
    "continuous": RAW,
    "pressure": replace(RAW, accumulation=True),
    "full": FULL,
    "stress": replace(FULL, stress=True),
    "no_pressure": replace(FULL, accumulation=False),
    "no_interest": replace(FULL, interest=False),
    "no_liquidations": replace(FULL, forced=False),
    "no_news": replace(FULL, news=False),
    "fixed_exit": replace(FULL, dynamic=False),
    "no_reuse": replace(FULL, recycle=False),
    "expansion": replace(FULL, expansion=True),
    "expansion_stress": replace(FULL, expansion=True, stress=True),
    "patient": replace(FULL, patient=True),
    "selective": replace(FULL, patient=True, breadth=True),
    "selective_stress": replace(FULL, patient=True, breadth=True, stress=True),
    "retest": replace(FULL, patient=True, retest=True),
    "retest_stress": replace(FULL, patient=True, retest=True, stress=True),
    "filtered": replace(FULL, patient=True, retest=True, breadth=True, active=True),
    "filtered_stress": replace(FULL, patient=True, retest=True, breadth=True, active=True, stress=True),
    "limit": replace(FULL, patient=True, retest=True, breadth=True, active=True, limit=True),
    "limit_stress": replace(FULL, patient=True, retest=True, breadth=True, active=True, limit=True, stress=True),
}


def veto(strategy: Strategy, state: Conditions, btc_return: float) -> str:
    if round(btc_return, 12) < -.025:
        return "btc_drawdown"
    if strategy.interest and state.oi_change is not None and round(state.oi_change, 12) > .04 and btc_return < 0:
        return "rising_interest_in_decline"
    if (strategy.forced and state.long_sales is not None and state.short_buys is not None
            and state.long_sales > max(500_000, 2 * state.short_buys)):
        return "long_liquidations"
    if strategy.news and state.surprise is not None and state.surprise >= .5:
        return "hot_release"
    return ""


@dataclass
class Holding:
    symbol: str
    time: int
    signal: int
    raw: D
    entry: D
    qty: D
    paid: D
    risk: D
    peak: D
    stop: D
    due: int | None = None
    reason: str = "week_end"

    def update(self, now: int, last: np.ndarray, strategy: Strategy, lag: int) -> None:
        if self.due is not None or not last[5]:
            return
        close, low = D(str(last[4])), D(str(last[3]))
        # Compare with the stop that existed BEFORE this candle closed.
        if low <= self.stop:
            self.reason = "trail" if self.stop > self.entry else "stop"
        elif now - self.time >= (72 if strategy.dynamic else 48) * HOUR:
            self.reason = "expiry"
        elif strategy.dynamic and not strategy.patient and now - self.time >= 18 * HOUR and close <= self.entry:
            self.reason = "stalled"
        else:
            self.peak = max(self.peak, close)
            if strategy.dynamic and self.peak >= self.entry * (1 + self.risk):
                self.stop = max(self.stop, self.peak * (1 - self.risk * D("0.75")))
            return
        self.due = now + lag * HOUR


def _buy(idea: Signal, bars: np.ndarray, index: int, rule: InstrumentRules, cash: D,
         costs: Costs, lag: int, limit: bool) -> Holding | None:
    raw = D(str(bars[index, 1]))
    now = int(bars[index, 0])
    if (rule.symbol != idea.symbol or rule.venue != "binance" or rule.quote != "USDT"
            or now != idea.time + lag * HOUR):
        raise ValueError("Wrong venue, symbol or execution time")
    distance, anchor = D(str(idea.risk)), D(str(idea.price))
    if not D("0.03") <= distance <= D("0.08") or not anchor.is_finite() or anchor <= 0:
        raise ValueError("Bad risk or anchor")
    floor = anchor * (1 - distance)
    if (raw <= floor or raw > anchor * D("1.02") or not bars[index, 5]
            or any(not row[5] or D(str(row[3])) <= floor for row in bars[index-lag:index])):
        return None
    if limit:
        # A bid valid for a single hour, rounded down, with no price improvement.
        price = anchor * D(".997") // rule.tick_size * rule.tick_size
        raw = price
    else:
        price = costs.buy(float(raw), rule.tick_size)
    unit = price * (1 + costs.fee)
    protected = costs.sell(float(price * (1-distance)), rule.tick_size) * (1-costs.fee)
    if price <= 0 or protected <= 0:
        return None
    # Trade sizes use only the last closed hour. Realized loss can exceed planned risk.
    qty = min(cash / unit, BUDGET / SLOTS / unit, BUDGET * D(".01") / (unit - protected),
              D(str(bars[index-1, 5])) / 100, D(str(bars[index-1, 6])) / (100 * unit))
    if rule.max_quantity is not None:
        qty = min(qty, rule.max_quantity)
    if rule.max_notional is not None:
        qty = min(qty, rule.max_notional / price)
    try:
        price, qty = rule.align_limit(price, qty)
        rule.align_limit(protected, qty)
    except MarketError:
        return None
    paid = price * qty * (1 + costs.fee)
    if not ZERO < paid <= min(cash, BUDGET / SLOTS):
        raise ValueError("Over-allocation")
    return Holding(idea.symbol, now, idea.time, raw, price, qty, paid, distance, price,
                   price * (1-distance))


def _exit(item: Holding, bar: np.ndarray, rule: InstrumentRules, costs: Costs) -> tuple[D, dict]:
    raw = D(str(bar[1]))
    price, qty = rule.align_limit(costs.sell(float(raw), rule.tick_size), item.qty)
    if qty != item.qty:
        raise ValueError("Invalid sale quantity")
    proceeds = qty * price * (1 - costs.fee)
    if proceeds <= 0:
        raise ValueError("Invalid sale")
    return proceeds, {"symbol": item.symbol, "signal": item.signal, "entry": item.time,
                      "exit": int(bar[0]), "paid": float(item.paid), "net": float(proceeds-item.paid),
                      "gross": float(qty*(raw-item.raw)), "fees": float(qty*(item.entry+price)*costs.fee),
                      "reason": item.reason, "received": float(proceeds)}


def simulate_week(panel: Mapping[str, np.ndarray], rules: Mapping[str, InstrumentRules],
                  signals: Mapping[int, Sequence[Signal]], drivers: Drivers,
                  start: int, strategy: Strategy) -> dict:
    """One Moscow week. No unsettled proceeds, forced reinvestment or leverage."""
    if (start + 3*HOUR - 4*86400) % (WEEK_HOURS * HOUR):
        raise ValueError("Not Monday 00:00 Moscow")
    btc = panel[BTC]
    first = (start - int(btc[0, 0])) // HOUR
    if first < WEEK_HOURS or first + WEEK_HOURS > len(btc) or btc[first, 0] != start:
        raise ValueError("Not enough warm-up or incomplete week")
    lag = 2 if strategy.stress else 1
    costs = Costs(fee=D(".004"), impact=D(".003")) if strategy.stress else Costs()
    cash = peak = minimum = BUDGET
    drawdown = ZERO
    held: dict[str, Holding] = {}
    pending: dict[str, Signal] = {}
    cooldown: dict[str, int] = {}
    counters: Counter[str] = Counter()
    trades = []
    opened = peak_slots = 0
    thin = False
    for hour in range(WEEK_HOURS):
        i = first + hour
        now = start + hour*HOUR
        final = hour == WEEK_HOURS-1
        for symbol, position in list(held.items()):
            bar = panel[symbol][i]
            position.update(now, panel[symbol][i-1], strategy, lag)
            due = position.due is not None and position.due <= now
            if (final or due) and bar[5]:
                if not due:
                    position.reason = "week_end"
                proceeds, record = _exit(position, bar, rules[symbol], costs)
                thin |= position.qty > D(str(bar[5])) / 20
                cash += proceeds
                trades.append(record)
                del held[symbol]
                cooldown[symbol] = now + 12 * HOUR
        state = drivers.at(now) if pending or now in signals else Conditions()
        change = float(btc[i-1, 4] / btc[i-25, 4] - 1)
        blocked = veto(strategy, state, change) if pending or now in signals else ""
        # A bid that ultimately misses must still tie up its slot and cash until
        # the end of this hour. Otherwise its low would leak into other orders.
        unfilled: dict[str, D] = {}
        for symbol, signal in list(pending.items()):
            if now < signal.time + lag*HOUR:
                continue
            del pending[symbol]
            entry = None if blocked else _buy(signal, panel[symbol], i, rules[symbol], cash, costs,
                                              lag, strategy.limit)
            if entry is None:
                counters["cancelled"] += 1
                continue
            cash -= entry.paid
            if strategy.limit and D(str(panel[symbol][i, 3])) > entry.entry * (1-costs.impact):
                counters["limit_missed"] += 1
                unfilled[symbol] = entry.paid
                continue
            held[symbol] = entry
            opened += 1
            thin |= entry.qty > D(str(panel[symbol][i, 5])) / 20
            if opened > SLOTS:
                counters["reused"] += 1
        if cash < ZERO or len(held) + len(pending) + len(unfilled) > SLOTS:
            raise ValueError("Cash or slot limit violated")
        peak_slots = max(peak_slots, len(held))
        minimum = min(minimum, cash)
        cash += sum(unfilled.values(), ZERO)
        value = cash + sum(p.qty * costs.sell(float(panel[s][i, 4]), rules[s].tick_size) * (1-costs.fee)
                           for s, p in held.items())
        peak = max(peak, value)
        drawdown = max(drawdown, (peak-value)/peak)
        if hour + lag >= WEEK_HOURS - 1 or (not strategy.continuous and hour >= 24):
            continue
        for idea in signals.get(now, ()):
            if idea.time != now or idea.symbol == BTC:
                raise ValueError("Misaligned idea")
            if strategy.retest != idea.retest or (strategy.breadth and not idea.favorable):
                continue
            if strategy.active and (not idea.active or hour + lag > WEEK_HOURS - 13):
                continue
            if strategy.accumulation and not (idea.accumulation or (strategy.expansion and idea.burst)):
                continue
            counters["setups"] += 1
            counters["with_interest"] += int(state.oi_change is not None)
            counters["with_liquidations"] += int(state.liquidations)
            counters["with_news"] += int(state.surprise is not None)
            if blocked:
                counters[blocked] += 1
                continue
            slots = len(held) if strategy.recycle else opened
            if slots + len(pending) + len(unfilled) >= SLOTS:
                counters["slots"] += 1
                continue
            s = idea.symbol
            if s in held or s in unfilled or s in pending or now < cooldown.get(s, 0):
                counters["duplicate"] += 1
                continue
            pending[s] = idea
            counters["signals"] += 1
    if held or pending or len(trades) != opened:
        raise ValueError("Unsettled week, cannot report closed PnL")
    net = cash-BUDGET
    if abs(sum(t["net"] for t in trades) - float(net)) > 1e-7:
        raise ValueError("Accounting error")
    return {"start": start, "return_pct": float(100*net/BUDGET), "entries": opened,
            "hit": net >= BUDGET * TARGET and not thin, "thin": bool(thin), "net": float(net),
            "trades": trades, "max_slots": peak_slots, "min_cash": float(minimum),
            "drawdown_pct": float(100*drawdown), "counts": dict(counters)}

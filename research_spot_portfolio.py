"""Cash-only spot portfolios. No exchange client, private data or order submission."""
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_CEILING
from decimal import Decimal as D

import numpy as np

from weekly_goal import WEEKLY_PROFIT_TARGET as TARGET

DAY = 86400
MSK = timezone(timedelta(hours=3))
FILL_DELAY = 9 * 3600
BUDGET = D(1000)
OPEN, HIGH, LOW, CLOSE, VOLUME, QUOTE, BUY_QUOTE, MORNING = range(8)


def midnight(date: str) -> int:
    return int(datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=MSK).timestamp())


@dataclass(frozen=True)
class Terms:
    tick: D
    step: D
    minimum: D
    maximum: D
    notional: D

    def __post_init__(self):
        if any(not x.is_finite() or x <= 0 for x in vars(self).values()) or self.minimum > self.maximum:
            raise ValueError("Invalid spot constraints")


@dataclass(frozen=True)
class Tape:
    start: int
    symbols: tuple[str, ...]
    terms: tuple[Terms, ...]
    bars: np.ndarray  # [field, day open in Moscow, asset]. NaN means unavailable.

    def __post_init__(self):
        if ((self.start + 10800) % DAY or not self.symbols or len(set(self.symbols)) != len(self.symbols)
                or len(self.symbols) != len(self.terms) or self.bars.ndim != 3 or self.bars.shape[0] != 8
                or self.bars.shape[2] != len(self.symbols) or self.bars.shape[1] < 2):
            raise ValueError("Invalid daily grid")

    def index(self, stamp: int) -> int:
        day, offset = divmod(stamp-self.start, DAY)
        if offset or not 0 <= day <= self.bars.shape[1]:
            raise ValueError("Outside Moscow daily grid")
        return day


@dataclass(frozen=True)
class Fees:
    fee: D = D(".002")
    impact: D = D(".0015")
    lag: int = 0  # extra days after 09:00 MSK on the signal date

    def __post_init__(self):
        if self.lag not in (0, 1) or not (0 <= self.impact < 1 and 0 <= self.fee < 1):
            raise ValueError("Unsupported execution assumptions")


CASES = {
    "base": Fees(),
    "stress": Fees(D(".004"), D(".003"), 1),
    "cost": Fees(D(".004"), D(".003")),
    "delay": Fees(lag=1),
    "raw": Fees(D(0), D(0)),
}


@dataclass(frozen=True)
class Decision:
    """Ranked new buys and permitted carryovers. None means no rebalance at all."""
    buy: tuple[int, ...]
    keep: tuple[int, ...]


@dataclass(frozen=True)
class Rule:
    slots: int
    max_days: int = 0
    cooldown: int = 0
    once: bool = False
    sizing: str = "full"

    def __post_init__(self):
        if (not 1 <= self.slots <= 16 or min(self.max_days, self.cooldown) < 0
                or self.sizing not in ("full", "reserve", "scale")):
            raise ValueError("Invalid portfolio rule")


@dataclass(frozen=True)
class Holding:
    asset: int
    signal: int
    day: int
    units: D
    raw: D
    fill: D
    debit: D


def price(raw: D, limit: Terms, costs: Fees, buy: bool) -> D:
    if buy:
        ticks = (raw * (1+costs.impact) / limit.tick).to_integral_value(rounding=ROUND_CEILING)
    else:
        ticks = raw * (1-costs.impact) // limit.tick
    return ticks * limit.tick


def purchase(asset: int, signal: int, day: int, amount: D, tape: Tape, costs: Fees) -> Holding | None:
    if signal < 1 or day-signal != costs.lag or amount <= 0:
        raise ValueError("Invalid execution clock or budget")
    raw = D(str(tape.bars[MORNING, day, asset]))
    previous = D(str(tape.bars[QUOTE, signal-1, asset]))
    if not raw.is_finite() or not previous.is_finite() or raw <= 0 or previous <= 0:
        return None
    limit = tape.terms[asset]
    px = price(raw, limit, costs, True)
    allocation = min(amount, previous * D(".001"))
    unit = px * (1 + costs.fee)
    size = min(allocation / unit, limit.maximum) // limit.step * limit.step
    if size < limit.minimum or size*px < limit.notional:
        return None
    debit = size*unit
    if debit > amount:
        raise ValueError("Allocation exceeded")
    return Holding(asset, signal, day, size, raw, px, debit)


def value(pos: Holding, raw: D, limit: Terms, costs: Fees) -> tuple[D, D]:
    """Current net disposal value and liquidation price. Unsellable dust has no value."""
    if not raw.is_finite() or raw <= 0:
        return D(0), D(0)
    px = price(raw, limit, costs, False)
    if pos.units*px < limit.notional:
        return D(0), D(0)
    return pos.units*px*(1-costs.fee), px


def sized_amount(tape: Tape, rule: Rule, book: dict[int, Holding], cash: D,
                 day: int, signal: int, asset: int) -> D:
    """Limit new exposure at the opening trade. Use no returns after the signal for sizing."""
    available = cash / (rule.slots-len(book))
    if rule.sizing == "full":
        return available
    gross = D(0)
    for k, position in book.items():
        opening = D(str(tape.bars[MORNING, day, k]))
        if not opening.is_finite() or opening <= 0:
            return D(0)
        gross += position.units*opening
    capital = gross+cash
    cap = fraction = D(".40") if rule.sizing == "reserve" else D(".60")
    if rule.sizing == "scale":
        if signal < 29:
            return D(0)
        path = tape.bars[CLOSE, signal-29:signal, asset]
        if not np.all(np.isfinite(path) & (path > 0)):
            return D(0)
        volatility = math.sqrt(7)*float(np.std(np.diff(np.log(path)), ddof=1))
        if volatility > 0:
            fraction = min(cap, D(".03")/D(str(volatility)))
    room = max(D(0), cap*capital-gross)
    return min(available, room, fraction*capital/rule.slots)


def simulate(tape: Tape, start: int, end: int, rule: Rule,
             signals: dict[int, Decision], costs: Fees = CASES["base"], *, initial: D = BUDGET,
             allow_partial: bool = False, weekly_exit: str = "carry") -> dict:
    """Use one cash account and carry holdings across weekly marks.

    Signals are keyed by absolute day indices. Buys use the opening trade on a
    separate 09:00 grid. A missed sale is retried before making new purchases.
    Final open holdings are marked, never treated as actual filled exits.
    Optional research policies order sales on Saturday or after a target close.
    Entry and exit instructions share the same delay and execution grid.
    """
    if weekly_exit not in ("carry", "calendar", "threshold"):
        raise ValueError("Unknown weekly exit policy")
    first, stop = tape.index(start), tape.index(end)
    if (first < 1 or first >= stop or ((stop-first) % 7 and not allow_partial)
            or datetime.fromtimestamp(start, MSK).weekday()):
        raise ValueError("Expected complete Moscow weeks")
    if not initial.is_finite() or initial <= 0:
        raise ValueError("Invalid starting capital")
    cash = prev_nav = peak = initial
    realized = prev_gross = worst = D(0)
    book: dict[int, Holding] = {}
    seen: set[int] = set()
    retry: set[int] = set()
    next_buy: dict[int, int] = {}
    weeks: list[dict] = []
    trades: list[dict] = []
    daily: list[float] = []
    entries = exits = rejected = lost = pending = marks = attempts = held = 0

    def record(pos: Holding, at: int, raw: D, px: D, received: D, kind: str) -> D:
        gross = pos.units * (raw-pos.raw)
        net = received - pos.debit
        trades.append({
            "symbol": tape.symbols[pos.asset], "signal": tape.start+pos.signal*DAY,
            "entry": tape.start+pos.day*DAY+FILL_DELAY, "exit": at, "kind": kind,
            "units": float(pos.units), "open": float(pos.raw), "buy": float(pos.fill), "debit": float(pos.debit),
            "close": float(raw), "sell": float(px), "credit": float(received),
            "gross": float(gross), "net": float(net), "cost": float(gross-net),
        })
        return gross

    early_signal: int | None = None
    for day in range(first, stop):
        # A position sold in the morning still carried risk from midnight until the fill.
        overnight = bool(book)
        signal = day-costs.lag
        pick = signals.get(signal) if signal >= first else None
        now = tape.start + day*DAY
        # Apply the cutoff to the decision day. A delayed order cannot react
        # to a close observed in the meantime.
        if (weekly_exit != "carry" and signal >= first
                and ((signal-first) % 7 >= 5 or (early_signal is not None and signal >= early_signal))):
            pick = Decision((), ())
        if pick is not None and (
            len(set(pick.buy)) != len(pick.buy) or len(set(pick.keep)) != len(pick.keep)
            or any(type(a) is not int or not 0 <= a < len(tape.symbols) for a in (*pick.buy, *pick.keep))
        ):
            raise ValueError("Unknown or duplicate candidate")
        for a, pos in list(book.items()):
            expired = rule.max_days and day-pos.day >= rule.max_days
            if a not in retry and not expired and (pick is None or a in pick.keep):
                continue
            raw = D(str(tape.bars[MORNING, day, a]))
            if not raw.is_finite() or raw <= 0:
                retry.add(a)
                pending += 1
                continue
            received, px = value(pos, raw, tape.terms[a], costs)
            kind = "dust" if not received else "retry" if a in retry else "time" if expired else "rule"
            realized += record(pos, now+FILL_DELAY, raw, px, received, kind)
            cash += received
            next_buy[a] = day+1+rule.cooldown
            del book[a]
            retry.discard(a)
            exits += 1
            lost += int(not received)
        if pick is not None and not retry:
            for a in pick.buy:
                if len(book) >= rule.slots or cash <= 0:
                    break
                if a in book or day < next_buy.get(a, 0) or (rule.once and a in seen):
                    continue
                attempts += 1
                amount = sized_amount(tape, rule, book, cash, day, signal, a)
                pos = purchase(a, signal, day, amount, tape, costs) if amount > 0 else None
                if pos is None:
                    rejected += 1
                    continue
                book[a] = pos
                cash -= pos.debit
                entries += 1
                seen.add(a)
        if cash < 0 or len(book) > rule.slots:
            raise ValueError("Overcommitted portfolio")
        held += int(overnight or bool(book))
        nav, gross = cash, realized
        for a, pos in list(book.items()):
            raw = D(str(tape.bars[CLOSE, day, a]))
            if not raw.is_finite() or raw <= 0:
                # A missing entire daily mark is never a sale at the previous good price.
                loss = record(pos, now+DAY-1, D(0), D(0), D(0), "unpriced")
                realized += loss
                gross += loss
                lost += 1
                next_buy[a] = day+1+rule.cooldown
                del book[a]
                retry.discard(a)
                continue
            received, px = value(pos, raw, tape.terms[a], costs)
            nav += received
            gross += pos.units*(raw-pos.raw)
            if day+1 == stop:
                record(pos, end-1, raw, px, received, "mark")
                marks += 1
        if nav <= 0:
            raise ValueError("No capital left for weekly denominator")
        daily.append(float(nav))
        peak = max(peak, nav)
        worst = max(worst, (peak-nav)/peak)
        length = (day-first) % 7 + 1
        if (weekly_exit == "threshold" and early_signal is None and length < 5
                and nav-prev_nav >= prev_nav*TARGET):
            early_signal = day+1
        if length == 7 or day+1 == stop:
            net = nav-prev_nav
            change = gross-prev_gross
            weeks.append({
                "start": now-(length-1)*DAY, "start_nav": float(prev_nav), "end_nav": float(nav),
                "net": float(net), "gross": float(change), "cost": float(change-net),
                "pct": float(100*net/prev_nav), "initial_pct": float(100*net/initial),
                "hit": length == 7 and net >= prev_nav*TARGET, "initial_hit": length == 7 and net >= initial*TARGET,
                "entries": entries, "exits": exits, "rejects": rejected, "attempts": attempts,
                "unfilled": pending, "lost": lost, "marks": marks, "exposed": held,
                "holdings": [tape.symbols[a] for a in book],
            })
            if weekly_exit != "carry":
                weeks[-1]["early_signal"] = None if early_signal is None else tape.start+early_signal*DAY
                early_signal = None
            if length != 7:
                weeks[-1]["partial_days"] = length
            prev_nav, prev_gross = nav, gross
            entries = exits = rejected = lost = pending = attempts = held = 0
    for series in (weeks, trades):
        if not math.isclose(math.fsum(row["net"] for row in series), daily[-1]-float(initial), abs_tol=1e-7):
            raise ValueError("Daily, weekly and trade ledgers must agree")
    return {"weeks": weeks, "trades": trades, "daily": daily, "drawdown": float(100*worst)}

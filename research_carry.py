"""Offline matched spot and linear perpetual positions. No trading clients."""
import math
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING
from decimal import Decimal as D
from itertools import pairwise

import numpy as np

from research_pullback import HOUR
from research_session import BUDGET
from research_weekly import TARGET, WEEK

# Matrix columns: timestamp, two OHLCV+quote candles, and mark OHLC.
TIME, SO, SH, SL, SC, SV, SQ, FO, FH, FL, FC, FV, FQ, MO, MH, ML, MC = range(17)
ZERO = D(0)
FRACTION = D("0.40")
DAY = 24 * HOUR


@dataclass(frozen=True)
class Terms:
    spot_tick: D
    perp_tick: D
    step: D
    minimum: D
    maximum: D
    spot_min: D
    perp_min: D

    def __post_init__(self):
        if any(not x.is_finite() or x <= 0 for x in vars(self).values()) or self.maximum < self.minimum:
            raise ValueError("Invalid spot or perpetual trading rules")


@dataclass(frozen=True)
class Policy:
    mode: str = "rolling"
    stress: bool = False
    adverse: bool = False
    strict: bool = False
    days: int = 28

    @property
    def lag(self) -> int:
        return 3 if self.stress else 1

    @property
    def multiplier(self) -> D:
        return D(2 if self.stress else 1)

    @property
    def allocation(self) -> D:
        return D(".25") if self.conservative else FRACTION

    @property
    def conservative(self) -> bool:
        return self.mode in ("reserve", "aligned")

    @property
    def exit_hours(self) -> int:
        if self.conservative:
            return 28 * 24
        return 168 if self.days > 28 else 72


ROLL = Policy()
CASES = {
    "rolling": ROLL,
    "stress": replace(ROLL, stress=True),
    "leg_risk": replace(ROLL, adverse=True),
    "weekly": Policy(mode="weekly", days=7),
    "weekly_stress": Policy(mode="weekly", days=7, stress=True),
    "top_rate": Policy(mode="top_rate", days=7),
    "liquid": Policy(mode="liquid", days=7),
    "persistent": replace(ROLL, strict=True),
    "persistent_stress": replace(ROLL, strict=True, stress=True),
    "slow": replace(ROLL, days=84),
    "slow_stress": replace(ROLL, days=84, stress=True),
    "reserve": Policy(mode="reserve", days=365),
    "reserve_stress": Policy(mode="reserve", days=365, stress=True),
    "reserve_legs": Policy(mode="reserve", days=365, adverse=True),
    "aligned": Policy(mode="aligned", days=365),
    "aligned_stress": Policy(mode="aligned", days=365, stress=True),
    "aligned_legs": Policy(mode="aligned", days=365, adverse=True),
}
# Research assumptions, not a customer's fee tier.
SPOT_FEE, SPOT_MOVE = D(".002"), D(".0015")
PERP_FEE, PERP_MOVE = D(".0006"), D(".001")


@dataclass(frozen=True)
class Market:
    bars: np.ndarray
    rates: np.ndarray  # fraction, settlement mark, proxy flag; absent rows are zero
    terms: Terms


def funding(bars: np.ndarray, observations: list[list]) -> np.ndarray:
    """Only hourly-boundary settlements are supported. Preserve actual rates and frequency."""
    start = int(bars[0, TIME]) * 1000
    end = start + len(bars) * 3600000
    received = np.zeros((len(bars), 3))
    previous = -1
    indices = []
    for stamp, rate, mark in observations:
        if not isinstance(stamp, int) or stamp <= previous:
            raise ValueError("Duplicate or unordered funding event")
        previous = stamp
        if not start <= stamp < end:
            continue
        i, offset = divmod(stamp - start, 3600000)
        if offset > 15000 or received[i, 1] or not math.isfinite(rate) or abs(rate) >= 1:
            raise ValueError("Invalid rate or unsupported settlement boundary")
        px = bars[i, MO] if mark is None else mark
        if not math.isfinite(px) or px <= 0:
            raise ValueError("Invalid settlement mark")
        received[i] = (rate, px, float(mark is None))
        indices.append(i)
    if (not indices or indices[0] >= 8 or len(bars)-indices[-1] > 8
            or any(b-a > 8 for a, b in pairwise(indices))):
        raise ValueError("Unverified funding coverage")
    return received


def validate(bars: np.ndarray, start: int, end: int) -> None:
    if (start % HOUR or end % HOUR or end <= start or bars.shape != ((end-start)//HOUR, 17)
            or not np.array_equal(bars[:, TIME], np.arange(start, end, HOUR))
            or not np.isfinite(bars).all()):
        raise ValueError("Invalid aligned panel")
    for col in (SO, FO, MO):
        o, h, low, c = bars[:, col:col+4].T
        if np.any(low <= 0) or np.any(low > np.minimum(o, c)) or np.any(h < np.maximum(o, c)):
            raise ValueError("Invalid OHLC")
        if col != MO:
            base, quote = bars[:, col+4:col+6].T
            tol = np.maximum(0.01, quote * 1e-6)
            if (np.any(base < 0) or np.any(quote < 0) or np.any(quote < base*low-tol)
                    or np.any(quote > base*h+tol)):
                raise ValueError("Invalid volume")


def exit_rate(market: Market, i: int, policy: Policy) -> float:
    """Same completed settlements on both sides of the aligned rule, even at warmup."""
    return float(market.rates[max(0, i-policy.exit_hours):i, 0].sum())


def rank(market: Market, i: int, policy: Policy) -> float | None:
    """Use completed hours only. The decision hour is excluded."""
    if i < 168 or i > len(market.bars):
        raise ValueError("Need seven days before the decision")
    past = market.bars[i-168:i]
    liquidity = min(past[:, SQ].sum(), past[:, FQ].sum())
    if liquidity < 14e6 or not np.all(past[-24:, [SQ, FQ]] > 0):
        return None
    basis = float(past[-1, FC] / past[-1, SC] - 1)
    if abs(basis) > .02:
        return None
    if policy.mode == "liquid":
        return float(liquidity)
    rates = market.rates[i-168:i, 0]
    week = float(rates.sum())
    if policy.conservative:
        # Reduce turnover and collateral shocks, avoid chasing the highest rate.
        if policy.mode == "aligned" and exit_rate(market, i, policy) <= 0:
            return None
        return float(liquidity) if week > 0 else None
    if policy.mode == "top_rate":
        return week
    carry = min(week, float(rates[-72:].sum()) * 7 / 3)
    if policy.strict and np.any(rates.reshape(7, 24).sum(axis=1) <= 0):
        return None
    # Charge entry discounts immediately. Do not book a favorable premium in advance.
    cost = 2 * policy.multiplier * (SPOT_FEE + PERP_FEE + SPOT_MOVE + PERP_MOVE)
    projected = carry * policy.days / 7 + min(0.0, basis) - float(cost)
    return projected if projected > 0 else None


def _price(raw: D, tick: D, move: D, buy: bool) -> D:
    if buy:
        return (raw * (1+move) / tick).to_integral_value(rounding=ROUND_CEILING) * tick
    return raw * (1-move) // tick * tick


@dataclass
class Pair:
    symbol: str
    time: int
    qty: D
    principal: D
    spot: D
    short: D
    entry_gap: D
    margin: D
    payouts: D = ZERO
    payments: int = 0

    def value(self, bar: np.ndarray, terms: Terms, policy: Policy, *, close: bool) -> tuple[D, D]:
        """Liquidation value of both legs net of exit costs, plus gross change in spread."""
        m = policy.multiplier
        spot = D(str(bar[SC if close else SO]))
        future = D(str(bar[FC if close else FO]))
        if policy.adverse and not close:
            future = D(str(bar[FH]))
        sale = _price(spot, terms.spot_tick, SPOT_MOVE*m, False)
        cover = _price(future, terms.perp_tick, PERP_MOVE*m, True)
        if sale <= 0:
            raise ValueError("Spot sale below tick")
        cash = self.margin + self.payouts + self.qty * (sale*(1-SPOT_FEE*m) + self.short - cover*(1+PERP_FEE*m))
        gross = self.qty * (self.entry_gap - (future - spot))
        return cash, gross

    def accrue(self, row: np.ndarray, *, boundary: bool) -> D:
        rate, mark, _ = row
        # If both events can occur within the same 15 s, do not claim a credit.
        if not mark or (boundary and rate >= 0):
            return ZERO
        payment = self.qty * D(str(rate)) * D(str(mark))
        self.payouts += payment
        self.payments += 1
        return payment


def open_pair(symbol: str, market: Market, i: int, principal: D, policy: Policy) -> Pair | None:
    if not 0 < i < len(market.bars) or principal <= ZERO:
        raise ValueError("Invalid entry")
    terms, bar, previous = market.terms, market.bars[i], market.bars[i-1]
    if min(bar[SV], bar[FV]) <= 0:
        return None
    spot, future = D(str(bar[SO])), D(str(bar[FO]))
    if abs(future/spot - 1) > D(".02"):
        return None
    if policy.adverse:
        future = D(str(bar[FL]))
    m = policy.multiplier
    buy = _price(spot, terms.spot_tick, SPOT_MOVE*m, True)
    short = _price(future, terms.perp_tick, PERP_MOVE*m, False)
    unit = buy*(1+SPOT_FEE*m) + short*PERP_FEE*m
    size = min(principal*policy.allocation / unit, principal*policy.allocation / max(short, D(str(bar[MO]))),
               terms.maximum, D(str(min(previous[SV], previous[FV]))) / 100)
    qty = size // terms.step * terms.step
    if qty < terms.minimum or qty*buy < terms.spot_min or qty*short < terms.perp_min:
        return None
    margin = principal - qty*unit
    if margin < qty*short or margin < principal*(1-policy.allocation):
        raise ValueError("Insufficient independent collateral")
    return Pair(symbol, int(bar[TIME]), qty, principal, buy, short, future-spot, margin)


def replay(markets: dict[str, Market], first: int, end: int, policy: Policy) -> dict:
    """One matched pair at a time. Mark to net exit value every Sunday, including all idle capital."""
    if (not markets or first >= end or (end-first) % WEEK
            or (first + 3*HOUR - 4*DAY) % WEEK
            or policy.mode not in ("weekly", "rolling", "liquid", "top_rate", "reserve", "aligned")):
        raise ValueError("Invalid group, boundaries or rule")
    for market in markets.values():
        reference = market.bars
        if (reference[0, TIME] != first-WEEK+3*HOUR or reference[-1, TIME] != end-HOUR
                or len(reference) != (end-first)//HOUR + 165 or market.rates.shape != (len(reference), 3)):
            raise ValueError("Missing or unequal histories")
    cash = start_nav = high = BUDGET
    realized_basis = start_basis = payouts = start_pay = drawdown = ZERO
    pos: Pair | None = None
    pending: tuple[int, str] | None = None
    due: tuple[int, str] | None = None
    next_scan = first
    weekly = not policy.conservative and policy.mode != "rolling"
    trades: list[dict] = []
    windows: list[dict] = []
    signals = buys = exits = rejected = events = estimates = 0
    peak_leverage = ZERO
    plan = ""
    for i, t in enumerate(range(first, end, HOUR), 165):
        last = t+HOUR == end
        boundary = (t + HOUR - first) % WEEK == 0
        if t % DAY == 0:
            if pos is None and pending is None and t >= next_scan and (
                    not weekly or (t-first) % WEEK == 3*HOUR):
                candidates = []
                for sym, market in markets.items():
                    score = rank(market, i, policy)
                    if score is not None:
                        candidates.append((score, sym))
                if candidates:
                    _, sym = max(candidates)
                    pending = (t + policy.lag * HOUR, sym)
                    signals += 1
            elif pos is not None and not weekly and due is None:
                recent = exit_rate(markets[pos.symbol], i, policy)
                if recent <= 0 or t+policy.lag*HOUR-pos.time >= policy.days*DAY:
                    due = (t + policy.lag * HOUR, "reversal" if recent <= 0 else "horizon")
        if pending and pending[0] == t:
            if pos is not None:
                raise ValueError("Double allocation")
            sym = pending[1]
            pos = open_pair(sym, markets[sym], i, cash, policy)
            pending = None
            if pos is None:
                rejected += 1
            else:
                buys += 1
                plan = sym
        equity, gross_total = cash, realized_basis
        if pos is not None:
            market = markets[pos.symbol]
            bar = market.bars[i]
            scheduled = due is not None and due[0] <= t
            selling = bool(scheduled or last or (weekly and boundary))
            if selling and min(bar[SV], bar[FV]) <= 0:
                raise ValueError("Cannot assume both legs closed during a halt")
            payment = market.rates[i]
            previous_payments = pos.payments
            paid = pos.accrue(payment, boundary=selling or pos.time == t)
            if pos.payments > previous_payments:
                events += 1
                estimates += int(payment[2])
            payouts += paid
            # At an open exit there is no exposure to the subsequent hourly high.
            mark = D(str(bar[MO if selling else MH]))
            collateral = pos.margin + pos.payouts + pos.qty*(pos.short-mark)
            notional = pos.qty * mark
            if collateral <= notional * D(".10"):
                raise ValueError("Isolated collateral stress failed; historical liquidation data required")
            peak_leverage = max(peak_leverage, notional/collateral)
            if not selling and collateral < notional * D("1.15"):
                due = (t+HOUR, "margin_guard")
            equity, gross = pos.value(bar, market.terms, policy, close=not selling)
            gross_total += gross
            if selling:
                reason = due[1] if due and scheduled else ("end" if last else "week")
                trades.append({"symbol": pos.symbol, "entry": pos.time, "exit": t, "qty": float(pos.qty),
                               "principal": float(pos.principal), "spot": float(pos.spot), "perp": float(pos.short),
                               "margin": float(pos.margin), "payments": pos.payments, "reason": reason,
                               "funding": float(pos.payouts), "basis": float(gross), "net": float(equity-cash)})
                exits += 1
                cash, realized_basis = equity, gross_total
                pos = None
                due = None
                next_scan = t + (0 if weekly else DAY)
        if equity <= 0:
            raise ValueError("Nonpositive portfolio valuation")
        high = max(high, equity)
        drawdown = max(drawdown, (high-equity)/high)
        if boundary:
            delta = equity-start_nav
            basis = gross_total-start_basis
            received = payouts-start_pay
            windows.append({"start": t+HOUR-WEEK, "start_nav": float(start_nav), "end_nav": float(equity),
                            "net": float(delta), "return_pct": float(100*delta/start_nav),
                            "fixed_pct": float(100*delta/BUDGET), "hit": delta >= TARGET*start_nav,
                            "fixed_hit": delta >= TARGET*BUDGET, "drawdown_pct": float(100*drawdown),
                            "basis": float(basis), "funding": float(received), "cost": float(basis+received-delta),
                            "signals": signals, "opens": buys, "closes": exits, "rejected": rejected,
                            "payments": events, "estimated_marks": estimates, "last_symbol": plan,
                            "carried": pos is not None, "peak_short_ratio": float(peak_leverage)})
            start_nav, start_basis, start_pay, high = equity, gross_total, payouts, equity
            signals = buys = exits = rejected = events = estimates = 0
            drawdown = peak_leverage = ZERO
            plan = pos.symbol if pos else ""
    if pos or pending or len(windows) != (end-first)//WEEK:
        raise ValueError("Incomplete simulation")
    for records in (trades, windows):
        if not math.isclose(math.fsum(r["net"] for r in records), float(cash-BUDGET), abs_tol=1e-7):
            raise ValueError("Trade ledger disagrees with weekly equity")
    return {"weeks": windows, "trades": trades}

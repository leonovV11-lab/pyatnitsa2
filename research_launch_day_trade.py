"""V18 execution layer, isolated from scoring and ordering.

All offsets identify 5m opens relative to the block. Cash flows settle only
at the end of a bar. The upper bounds use hindsight and never feed scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research_launch_day_source import STEP

SCALE = 100_000_000
EXIT_BARS = 6


@dataclass(frozen=True)
class Costs:
    lag: int
    fee: float
    impact: float
    participation: float
    minimum: float

    @property
    def buy(self):
        return (1 + self.impact) * (1 + self.fee)

    @property
    def sell(self):
        return (1 - self.impact) * (1 - self.fee)


BASE = Costs(1, 0.002, 0.0015, 0.01, 10.0)
HEAVY = Costs(3, 0.004, 0.003, 0.005, 20.0)


@dataclass(frozen=True)
class Route:
    costs: Costs
    reference: np.ndarray
    guard: np.ndarray
    quoted: np.ndarray
    buy: np.ndarray
    capacity: np.ndarray
    status: np.ndarray
    trigger: np.ndarray
    reason: np.ndarray
    due: np.ndarray
    prices: np.ndarray
    volume: np.ndarray
    high: np.ndarray
    price_return: np.ndarray


@dataclass(frozen=True)
class Settlement:
    reserve: np.ndarray
    status: np.ndarray
    filled: np.ndarray
    units: np.ndarray
    sold: np.ndarray
    left: np.ndarray
    cost: np.ndarray
    income: np.ndarray
    gross: np.ndarray
    fee: np.ndarray
    drag: np.ndarray
    pnl: np.ndarray
    net: np.ndarray


def at_most(a, b):
    """Inclusive thresholds: allow four adjacent doubles for decimal products."""
    return a <= b + 4 * np.spacing(b)


def exit_rule(close, buy, costs):
    lag = costs.lag
    n = len(buy)
    # Latest possible time to decide and still have 6 attempts left.
    cutoff = STEP - EXIT_BARS - lag - 1
    series = close[lag : cutoff + 1]
    gap = ~np.isfinite(series) | (series <= 0)
    peak = np.maximum.accumulate(np.where(gap, 0.0, series), axis=0)
    stop = at_most(series, buy * 0.975)
    trail = at_most(buy * 1.03, peak) & at_most(series, peak * 0.9875)
    hit = gap | stop | trail
    hit[-1, :] = True
    first = np.argmax(hit, axis=0)
    j = np.arange(n)
    reason = np.select(
        [gap[first, j], stop[first, j], trail[first, j]],
        ["gap", "stop", "trail"],
        default="time",
    )
    trigger = first + lag
    due = trigger + 1 + lag
    return trigger, reason, due


def execution(a: np.ndarray, reference: np.ndarray, costs: Costs) -> Route:
    n = len(reference)
    if (
        reference.shape != (n,)
        or a.shape != (STEP, n, 9)
        or not np.all(np.isfinite(reference) & (reference > 0))
        or costs not in (BASE, HEAVY)
    ):
        raise ValueError("invalid execution grid or quotes")
    lag = costs.lag
    op, hi, _, close, qty, q, trades, _, _ = a.transpose(2, 0, 1)
    live = (qty > 0) & (q > 0) & (trades > 0) & (close > 0) & (op > 0)
    vwap = np.divide(q, qty, out=np.zeros_like(q), where=live)
    guard = close[lag - 1]
    ok = live[lag - 1] & (np.abs(guard / reference - 1) <= 0.005 + 1e-14)
    # Minimise favourable execution assumptions within the observed bar.
    quoted = np.where(live[lag], np.maximum(op[lag], vwap[lag]), 0.0)
    buy = quoted * (1 + costs.impact)
    status = np.select(
        [~ok, ~live[lag], ~at_most(buy, reference * 1.005)],
        ["guard", "absent", "limit"],
        default="ready",
    )
    capacity = np.where(status == "ready", qty[lag] * costs.participation, 0.0)
    trigger, reason, due = exit_rule(close, buy, costs)
    j = np.arange(n)
    rows = due[:, None] + np.arange(EXIT_BARS)
    prices = vwap[rows, j[:, None]]
    volume = np.where(
        live[rows, j[:, None]], qty[rows, j[:, None]] * costs.participation, 0.0
    )
    high = np.max(
        np.where(live[lag + 1 :], np.maximum(hi[lag + 1 :], vwap[lag + 1 :]), 0.0),
        axis=0,
    )
    return Route(
        costs,
        reference,
        guard,
        quoted,
        buy,
        capacity,
        status,
        trigger,
        reason,
        due,
        prices,
        volume,
        high,
        close[-1] / reference - 1,
    )


def lots(x):
    # All volume arithmetic is on a grid. Never round a fractional lot up.
    if not np.all(np.isfinite(x) & (x >= 0)):
        raise ValueError("non-finite or negative volume")
    scaled = x * SCALE
    if (scaled > 8e18).any():
        raise ValueError("outside the integer volume representation")
    out = np.floor(scaled).astype(np.int64)
    # Multiplication can round to the next integer when x is just below it.
    out -= (out / SCALE > x).astype(np.int64)
    # Conversely .29 * 10**8 is slightly below an integer in binary.
    return out + (((out + 1) / SCALE <= x) & (out < 2**53 - 1)).astype(np.int64)


def settle(p: Route, reserve: np.ndarray) -> Settlement:
    if reserve.shape != p.buy.shape or not np.all(np.isfinite(reserve) & (reserve > 0)):
        raise ValueError("one positive funded size per attempt is required")
    c = p.costs
    attempt = p.status == "ready"
    requested = np.divide(
        reserve, p.quoted * c.buy, out=np.zeros_like(p.buy), where=attempt
    )
    take = lots(np.minimum(requested, p.capacity))
    units = take / SCALE
    gross_cost = units * p.quoted
    cost = gross_cost * c.buy
    # Reject an undersized partial purchase after volume and quantity rounding.
    filled = attempt & (at_most(c.minimum, units * p.buy))
    status = np.where(attempt, np.where(filled, "bought", "small"), p.status)
    take[~filled] = 0
    units[~filled] = 0
    cost[~filled] = 0
    gross_cost[~filled] = 0
    available = lots(p.volume)
    available = np.minimum(available, take[:, None])
    # Six separate steps avoid overflow in a cumulative sum of large capacities.
    left = take.copy()
    for col in available.T:
        np.minimum(col, left, out=col)
        left -= col
    sold = available / SCALE
    gross_income = np.sum(p.prices * sold, axis=1)
    income = gross_income * c.sell
    gross = gross_income - gross_cost
    fee = c.fee * (gross_cost * (1 + c.impact) + gross_income * (1 - c.impact))
    drag = c.impact * (gross_income + gross_cost)
    pnl = income - cost
    net = pnl / reserve
    if (
        (cost > reserve + 1e-8).any()
        or (units > p.capacity).any()
        or (sold > p.volume).any()
        or (left < 0).any()
        or not np.all(np.isfinite(net) & (net >= -1 - 1e-12))
        or not np.allclose(pnl, gross - fee - drag, rtol=1e-12, atol=1e-9)
    ):
        raise ArithmeticError("cash, cost or participation mismatch")
    return Settlement(
        reserve,
        status,
        filled,
        units,
        sold,
        left / SCALE,
        cost,
        income,
        gross,
        fee,
        drag,
        pnl,
        net,
    )


def potential(p: Route, best):
    ratio = np.divide(
        best * p.costs.sell,
        p.quoted * p.costs.buy,
        out=np.zeros_like(best),
        where=p.status == "ready",
    )
    return np.maximum(0.0, ratio - 1.0)


def optimistic(p: Route) -> tuple[float, float]:
    """Optimistic bounds under the same entry rules with a perfect choice."""

    def bound(best):
        return float(0.1 * np.sort(potential(p, best))[-9:].sum())

    a, b = bound(np.max(p.prices, axis=1)), bound(p.high)
    if a > b + 1e-10:
        raise ArithmeticError("exit envelope inversion")
    return a, b


def marks(p: Route, r: Settlement, a: np.ndarray, ids=None) -> np.ndarray:
    """End-of-bar change vs reserved cash for individual executions."""
    if a.shape == (STEP, len(p.buy), 9):
        a = a[:, :, 3]
    if a.shape != (STEP, len(p.buy)):
        raise ValueError("expected the same assets as the simulated fills")
    if ids is None:
        ids = np.arange(len(p.buy))
    nav = np.zeros((STEP, len(ids)))
    held = r.units[ids].copy()
    price = p.quoted[ids].copy()
    income = np.zeros_like(price)
    for j in range(p.costs.lag, STEP):
        close = a[j, ids]
        price = np.where(np.isfinite(close) & (close > 0), close, price)
        offset = j - p.due[ids]
        selected = np.flatnonzero((offset >= 0) & (offset < EXIT_BARS))
        sales = ids[selected], offset[selected]
        piece = r.sold[sales]
        income[selected] += piece * p.prices[sales] * p.costs.sell
        held[selected] = np.maximum(0, held[selected] - piece)
        held[offset >= EXIT_BARS - 1] = 0
        nav[j] = income - r.cost[ids] + held * price * p.costs.sell
    if not np.allclose(nav[-1], r.pnl[ids], rtol=1e-12, atol=1e-8):
        raise ArithmeticError("overnight residue")
    return nav

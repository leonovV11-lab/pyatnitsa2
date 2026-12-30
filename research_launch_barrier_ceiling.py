"""Foresight upper bounds for V23. Never imported by prediction or execution.

Each candidate gets a free subminimum tail, the largest permitted purchase,
and nonnegative returns on individual portions. This is a relaxation of the
book, not even a hindsight portfolio. The optional LP only proposes prices.
An integer certificate checked without a solver is the reported upper bound.
"""

from __future__ import annotations

import importlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal

import numpy as np

from research_launch_adaptive_book import MAX_HELD, MAX_NEW
from research_launch_adaptive_features import HOUR, STEP, TIME_EXIT
from research_launch_barrier_event import cross
from research_launch_day_source import DAY
from research_launch_day_trade import BASE
from research_launch_okx_fills import Grid, dec, floor_step, live, purchase, sell

SLOTS = DAY // STEP
SCALE = 1_000_000
KEEP = Decimal(1) - dec(BASE.fee)
ADVERSE = Decimal(1) - dec(BASE.impact)
BUY = Decimal(1) + dec(BASE.impact)


@dataclass(frozen=True)
class Arc:
    day: int
    begin: int
    end: int
    asset: int
    carry: bool
    gain: int


def net_bid(g: Grid, price: Decimal):
    return g.lot * KEEP * g.tick * floor_step(price * ADVERSE, g.tick)


def signal(a, t, entry):
    first = t + BASE.lag
    end = min(t + TIME_EXIT, len(a) - HOUR)
    path = a[first:end]
    ratio = path[:, 3] / entry
    alert = np.flatnonzero(
        (path[:, 6] > 0) & ((ratio >= 1.05 - 1e-13) | (ratio <= 0.98 + 1e-13))
    )
    for k in alert:
        row = path[k]
        if live(row) and cross(float(row[3]), entry):
            return first + int(k) + 1
    return end


def closing(a, j, first):
    for b in range(j - 1, first - 1, -1):
        if live(a[b]):
            return float(a[b, 3])
    raise ValueError("missing entry close")


def ceilings(a: np.ndarray, g: Grid, t: int, price: float, limit: float, asset: int):
    """All offsets count 5m closes since the flat midnight start of the run."""
    if (
        t < 0
        or t % STEP
        or t >= len(a)
        or len(a) % DAY
        or a.shape != (len(a), 7)
        or asset < 0
    ):
        raise ValueError("invalid history")
    if t >= len(a) - HOUR:
        return []
    bought = t + BASE.lag
    bar = a[bought]
    entry = purchase(g, price, min(limit, 100.0), a[bought - 1], bar, BASE)
    if not entry.steps:
        return []
    # All smaller successful orders have the same execution price and signal.
    # k units purchased after fee cost at least k*basis. A sub-minimum tail
    # from a prior buy may be sold with them at zero incremental cost.
    ref = max(dec(bar[0]), dec(bar[5]) / dec(bar[4]))
    ask = g.tick * (ref * BUY / g.tick).to_integral_value(rounding=ROUND_CEILING)
    if float(ask) != entry.price:
        raise ArithmeticError("unexpected price")
    return post_entry(a, g, t, ask, entry.steps, asset)


def post_entry(a: np.ndarray, g: Grid, t: int, ask: Decimal, steps: int, asset: int):
    """Optimistic sale path shared by the two offline capacity checks."""
    if (
        t < 0
        or t % STEP
        or t >= len(a) - HOUR
        or len(a) % DAY
        or a.shape != (len(a), 7)
        or not ask.is_finite()
        or ask <= 0
        or steps <= 0
        or asset < 0
    ):
        raise ValueError("invalid entry for exit bound")
    bought = t + BASE.lag
    basis = ask * g.lot / KEEP
    tail = g.minimum - 1
    left = steps + tail
    earliest = signal(a, t, float(ask)) + BASE.lag
    begin = t
    arcs = []
    while left >= g.minimum and begin < len(a):
        day = begin // DAY
        boundary = (day + 1) * DAY
        release = boundary
        carry = begin > t
        gain = Decimal(0) if carry else tail * basis
        revenue = Decimal(0)
        terms = 0
        for j in range(max(begin, earliest), boundary):
            row = a[j]
            sale = sell(g, left, row, BASE)
            if sale.steps:
                release = min(release, j + 1)
                p = net_bid(g, dec(row[5]) / dec(row[4]))
                gain += max(Decimal(0), p - basis) * sale.steps
                revenue += p * sale.steps
                terms += 1
                left -= sale.steps
                if left < g.minimum:
                    break
        if left >= g.minimum:
            p = net_bid(g, dec(closing(a, boundary, bought)))
            gain += max(Decimal(0), p - basis) * left
            revenue += p * left
            terms += 1
            # The next day's starting NAV includes every carried active lot.
            basis = p
        # The increase cannot exceed the total proceeds, even for free lots.
        # Round upwards, then allow an extra micro-USDT per summand and entry.
        amount = (
            int((min(gain, revenue) * SCALE).to_integral_value(rounding=ROUND_CEILING))
            + terms
            + 1
        )
        arcs.append(
            Arc(
                day,
                (begin % DAY) // STEP,
                (release - day * DAY + STEP - 1) // STEP,
                asset,
                carry,
                amount,
            )
        )
        begin = boundary
    return arcs


def capacities(key: tuple[str, int, int]):
    name, t, asset = key
    if not 0 <= t < SLOTS:
        raise ValueError("outside day")
    if name == "asset" and asset >= 0:
        return 1
    if asset != -1 or name not in ("held", "entry"):
        raise ValueError("unregistered resource")
    return MAX_HELD if name == "held" else MAX_NEW


def resources(q: Arc):
    if (
        not 0 <= q.begin < q.end <= SLOTS
        or q.gain < 0
        or q.day < 0
        or q.asset < 0
        or (q.carry and q.begin)
    ):
        raise ValueError("invalid holding range")
    if not q.carry:
        yield "entry", q.begin, -1
    for k in range(q.begin, q.end):
        yield "held", k, -1
        yield "asset", k, q.asset


def coarse(arcs: list[Arc]):
    """Ignore slot occupancy except for up to eight distinct overnight assets."""
    carry = {}
    new = defaultdict(list)
    for q in arcs:
        if q.carry:
            carry[q.asset] = max(q.gain, carry.get(q.asset, 0))
        else:
            new[q.begin].append(q.gain)
    v = sum(sorted(carry.values(), reverse=True)[:MAX_HELD])
    return v + sum(sum(sorted(x, reverse=True)[:MAX_NEW]) for x in new.values())


def certificate(arcs: list[Arc], prices: dict):
    """For every possible subset, sum of prices times usage is <= capacity cost.

    Add the positive part of each arc's uncovered value, even those of arcs
    which cannot occur together. Any integer prices >= 0 yield a valid bound.
    """
    if len({q.day for q in arcs}) > 1:
        raise ValueError("incompatible calendars")
    total = 0
    for key, price in prices.items():
        if type(price) is not int or price < 0:
            raise ValueError("invalid dual price")
        total += capacities(key) * price
    for q in arcs:
        cost = sum(prices.get(key, 0) for key in resources(q))
        total += max(0, q.gain - cost)
    return total


def optimize(arcs: list[Arc]):
    """Numerical proposals only. No solver objective enters the final bound."""
    large = [q for q in arcs if q.gain >= 100 or len(arcs) < 100]
    if not large:
        return {}
    keys = Counter(k for q in large for k in resources(q))
    ix = {k: j for j, k in enumerate(k for k, c in keys.items() if c > capacities(k))}
    if not ix:
        return {}
    constraints = importlib.import_module("scipy.sparse")
    solver = importlib.import_module("scipy.optimize")
    rows = []
    cols = []
    for j, q in enumerate(large):
        for k in resources(q):
            if k in ix:
                rows.append(ix[k])
                cols.append(j)
    mat = constraints.csc_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(ix), len(large))
    )
    result = solver.linprog(
        [-q.gain for q in large],
        A_ub=mat,
        b_ub=[capacities(k) for k in ix],
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not result.success:
        raise ArithmeticError("solver did not produce a proposal")
    marginals = result.ineqlin.marginals
    return {
        k: round(float(-marginals[j])) for k, j in ix.items() if marginals[j] < -0.5
    }

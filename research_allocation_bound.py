"""An optimistic ex-post comparison on the registered spot execution grid only."""

import math
from decimal import Decimal as D
from fractions import Fraction as F

import numpy as np

from research_allocation_data import AGE, CLOSE, WARM, WEEK, Panel
from research_breadth_cash import round_order
from research_network_book import dispose
from research_relay_cash import Assumption, Cases
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

ONE = F(1)
ZERO = F(0)
TARGET = ONE + F(GOAL)


def marks(q: np.ndarray, c: Assumption) -> list[F] | None:
    if not np.isfinite(q[:, CLOSE]).all() or np.any(q[:, AGE] != 0):
        return None
    return [F(dispose(float(price), D(1), c)[1]) for price in q[:, CLOSE]]


def advance(
    cash: F, positions: list[F], buys: list[F], sales: list[F]
) -> tuple[F, list[F]]:
    # All states draw from the previous block only, including the cash leg.
    available = max(cash, max(x * px for x, px in zip(positions, sales, strict=True)))
    hold = [
        max(x, cash / px) if px else x for x, px in zip(positions, buys, strict=True)
    ]
    return available, hold


def ceiling(p: Panel, case: str) -> dict:
    c = Cases[case]
    n = len(p.symbols)
    factors = []
    flat = []
    for start in range(WARM, WARM + p.steps, WEEK):
        first = marks(p.bars[start - 1], c)
        last = marks(p.bars[start + WEEK - 1], c)
        initial = final = ONE
        coins = [ONE / v for v in first] if first else [ZERO] * n
        new = [ZERO] * n
        for row in p.bars[start : start + WEEK]:
            buys = []
            sales = []
            for item in row:
                x = float(item[c.delay - 1])
                y = next(
                    (
                        float(v)
                        for v in item[c.delay - 1 : c.delay + 2]
                        if math.isfinite(v)
                    ),
                    0.0,
                )
                buys.append(
                    F(round_order(D(str(x)) * (1 + c.impact), True) * (1 + c.fee))
                    if math.isfinite(x)
                    else ZERO
                )
                sales.append(F(dispose(y, D(1), c)[1]))
            initial, coins = advance(initial, coins, buys, sales)
            final, new = advance(final, new, buys, sales)
        flat.append(final)
        if first and last:
            factors.append(
                max(initial, max(v * z for v, z in zip(last, coins, strict=True)))
            )
        else:
            factors.append(None)
    return {
        "n": len(flat),
        "complete": sum(q is not None for q in factors),
        "hits": sum(q is not None and q >= TARGET for q in factors),
        "flat_hits": sum(q >= TARGET for q in flat),
        "factors": [float(q) if q is not None else None for q in factors],
        "flat_factors": [float(q) for q in flat],
    }


def verify(book: dict, limit: dict):
    for w, f, g in zip(
        book["weeks"], limit["factors"], limit["flat_factors"], strict=True
    ):
        growth = 1 + w["ratio"]
        if f is not None and growth > f + 1e-10:
            raise ValueError("Return exceeded the marked reference")
        if not (w["open_start"] or w["open_end"]) and growth > g + 1e-10:
            raise ValueError("Return exceeded the cash reference")

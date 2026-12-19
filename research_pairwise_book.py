"""Settlement labels for pairwise comparisons and weekly withdrawals from risk, never capital."""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np

from research_experts_book import Account
from research_experts_data import MARK, WARM, Market, Q, previous
from research_joint_liquidity import constrained, size
from research_network_book import dispose, trade
from research_pairwise_data import WEEK, window
from research_relay_cash import Cases, summarize
from research_spot_portfolio import BUDGET

UNIT = Decimal(250)
CASES = ("base", "stress")
Marks = tuple[np.ndarray, np.ndarray]
Week = tuple[Market, Marks]


def inputs(p: Market) -> list[Week]:
    quotes, ages = previous(p)
    return [
        (window(p, w), (quotes[w * 7 : w * 7 + 7], ages[w * 7 : w * 7 + 7]))
        for w in range(p.days // 7)
    ]


def isolated(p: Market, marks: Marks, i: int, key: str) -> float:
    """One unit of training capital. Handle stale observations using the complete execution path."""
    a = p.x[WARM:, i]
    if not np.isfinite(a[:6, MARK]).all():
        account = Account(cash=UNIT, nav=UNIT, gross=UNIT)
        t = np.zeros((7, len(p.names)))
        t[0, i] = 1.0
        constrained(p, t, key, account, *marks, 0)
        return account.weeks[0]["ratio"]
    c = Cases[key]
    k = (c.delay - 1) // 2
    buy = trade(float(a[0, k + 1]), UNIT, float(p.x[WARM - 1, i, Q]), c)
    if not buy:
        return 0.0
    close = float(a[6, k])
    value = Decimal(0)
    if math.isfinite(close):
        px, _ = dispose(close, buy.qty, c)
        quantity = size(buy.qty, buy.qty, px, float(a[5, Q]))
        if quantity:
            _, value = dispose(close, quantity, c)
    return float((value - buy.cost) / UNIT)


def outcome(p: Market, marks: Marks, assets: np.ndarray) -> np.ndarray:
    if (
        p.days != 7
        or assets.ndim != 1
        or assets.dtype.kind not in "iu"
        or len(assets) != len(np.unique(assets))
        or np.any(assets < 0)
        or np.any(assets >= len(p.names))
    ):
        raise ValueError("Invalid training window or instruments")
    return np.array(
        [min(isolated(p, marks, int(i), key) for key in CASES) for i in assets],
        dtype=np.float64,
    )


def replay(p: Market, data: list[Week], target: np.ndarray, key: str) -> dict:
    if (
        key not in CASES
        or target.shape != (p.days // 7, len(p.names))
        or len(data) != len(target)
        or not np.isfinite(target).all()
        or np.any(target < 0)
        or np.any(target > 0.5)
        or np.any(target.sum(1) > 1.0)
        or np.any(np.count_nonzero(target, axis=1) > 4)
    ):
        raise ValueError("Unregistered exposures, weeks or costs")
    a = Account()
    t = np.zeros((7, len(p.names)))
    for w, (q, marks) in enumerate(data):
        if (
            q.first != p.first + w * WEEK
            or q.days != 7
            or q.names != p.names
            or q.venue != p.venue
            or not np.shares_memory(q.x, p.x)
            or a.holdings
            or a.nav != a.cash
        ):
            raise ValueError("Wrong weekly data or open positions")
        old = len(a.trades)
        t[0] = target[w]
        constrained(q, t, key, a, *marks, 0)
        for tx in a.trades[old:]:
            tx["week"] = tx["sale_week"] = w
            for event in (*tx["buys"], *tx["fills"]):
                event["week"] = w
    a.trades.sort(key=lambda t: (t["entry"], t["symbol"]))
    s = summarize(a.weeks, a.trades, a.daily)
    active = sum(w["exposed"] > 0 for w in a.weeks)
    s.update(
        active=active,
        idle=len(a.weeks) - active,
        flat_hits=s["hits"],
        max_positions=a.max_open,
        max_exit_share=a.max_part,
        unknown_volume=a.unknown,
        **{
            v: sum(w[v] for w in a.weeks)
            for v in ("purchases", "sales", "partials", "uncertain", "capped")
        },
    )
    if (
        a.holdings
        or any(w["open_end"] or w["open_start"] for w in a.weeks)
        or s["trades"] != s["purchases"]
        or not math.isclose(s["cost"], float(a.costs), abs_tol=1.0e-8)
        or not math.isclose(
            math.fsum(t["net"] for t in a.trades),
            float(a.cash - BUDGET),
            abs_tol=1.0e-8,
        )
    ):
        raise ArithmeticError("Unreconciled positions, capital or costs")
    return {"summary": s, "weeks": a.weeks, "trades": a.trades, "daily": a.daily}

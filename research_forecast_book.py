"""One funded historical account. Cash stays on its assigned venue between decisions."""

from __future__ import annotations

import math

import numpy as np

from research_experts_book import Account
from research_experts_data import previous
from research_forecast_data import WEEK, Panel
from research_joint_liquidity import constrained
from research_relay_cash import Cases, summarize
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

Orders = list[set[tuple[str, str]]]


def _calendar(panels: dict[str, Panel]) -> tuple[int, int]:
    if (
        not panels
        or any(k != p.venue for k, p in panels.items())
        or len({(p.first, p.days) for p in panels.values()}) != 1
    ):
        raise ValueError("Unaligned wallets")
    p = next(iter(panels.values()))
    return p.first, p.days // 7


def targets(
    panels: dict[str, Panel], orders: Orders, slots: int
) -> dict[str, np.ndarray]:
    _, n = _calendar(panels)
    if len(orders) != n or slots not in (2, 4) or slots * len(panels) > 8:
        raise ValueError("Incorrect allocation horizon or capacity")
    out = {k: np.zeros((n, len(p.names))) for k, p in panels.items()}
    for w, selected in enumerate(orders):
        if len({s for v, s in selected}) != len(selected):
            raise ValueError("The same symbol cannot consume two allocations")
        for v, s in selected:
            if v not in panels:
                raise ValueError("Unfunded venue")
            out[v][w, panels[v].names.index(s)] = 1 / slots
        if any(z[w].sum() > 1 for z in out.values()):
            raise ValueError("Too many allocations")
    return out


def benchmark(panels: dict[str, Panel]) -> dict[str, np.ndarray]:
    """The comparison invests each venue's own cash 50/50 in BTC and ETH."""
    _, n = _calendar(panels)
    out = {}
    for k, p in panels.items():
        z = np.zeros((n, len(p.names)))
        z[:, [p.names.index("BTC"), p.names.index("ETH")]] = 0.5
        out[k] = z
    return out


def portfolio(
    panels: dict[str, Panel], weights: dict[str, np.ndarray], key: str
) -> dict:
    first, n = _calendar(panels)
    if key not in Cases or set(panels) != set(weights):
        raise ValueError("Unregistered cost or asset panel")
    c = Cases[key]
    keys = sorted(panels)
    initial = BUDGET / len(keys)
    funds = {k: Account(cash=initial, nav=initial, gross=initial) for k in keys}
    if sum(a.cash for a in funds.values()) != BUDGET:
        raise ValueError("Inexact funding")
    for k, p in panels.items():
        z = weights[k]
        if (
            z.shape != (n, len(p.names))
            or not np.isfinite(z).all()
            or np.any(z < 0)
            or np.any(z > 0.5)
            or np.any(z.sum(1) > 1)
        ):
            raise ValueError("Bad notional")
    if np.any(sum(np.count_nonzero(z, axis=1) for z in weights.values()) > 8):
        raise ValueError("Excessive simultaneous holdings")
    marks = {k: previous(p) for k, p in panels.items()}
    weeks = []
    trades = []
    for w in range(n):
        stamp = first + w * WEEK
        before = sum(a.cash for a in funds.values())
        booked = []
        parts = {}
        for k in keys:
            p = panels[k]
            a = funds[k]
            if a.holdings or a.nav != a.cash:
                raise ArithmeticError("Unsettled capital")
            old = len(a.trades)
            target = np.zeros((7, len(p.names)))
            target[0] = weights[k][w]
            price, age = marks[k]
            band = slice(7 * w, 7 * w + 7)
            constrained(p.section(stamp, 1), target, key, a, price[band], age[band], 0)
            if (
                a.holdings
                or a.cash != a.nav
                or a.cash < 0
                or a.unknown
                or a.max_part > 0.001
            ):
                raise ArithmeticError("Unsafe settlement")
            parts[k] = a.weeks[-1]
            for t in a.trades[old:]:
                t.update(venue=k, week=w, sale_week=w)
                for item in [*t["buys"], *t["fills"]]:
                    item["week"] = w
                booked.append(t)
        booked.sort(key=lambda t: (t["entry"], t["venue"], t["symbol"]))
        trades.extend(booked)
        after = sum(a.cash for a in funds.values())
        net = after - before
        gross = math.fsum(t["gross"] for t in booked)
        debit = math.fsum(t["debit"] for t in booked)
        fees = math.fsum(
            item["qty"] * item["price"] * float(c.fee)
            for t in booked
            for item in (*t["buys"], *t["fills"])
        )
        impact = math.fsum(
            item["qty"] * item["raw"] * float(c.impact)
            for t in booked
            for item in (*t["buys"], *t["fills"])
        )
        rounding = gross - float(net) - fees - impact
        if (
            debit > float(before) + 1e-7
            or rounding < -1e-7
            or not math.isclose(
                math.fsum(t["net"] for t in booked), float(net), abs_tol=1e-7
            )
        ):
            raise ArithmeticError("Capital or cost discrepancy")
        counts = {
            field: sum(row[field] for row in parts.values())
            for field in (
                "entries",
                "lost",
                "missed",
                "skipped",
                "stale",
                "capped",
                "sales",
                "purchases",
                "partials",
            )
        }
        bad = any(row["uncertain"] for row in parts.values())
        weeks.append(
            dict(
                start=stamp,
                start_nav=float(before),
                end_nav=float(after),
                net=float(net),
                gross=gross,
                cost=gross - float(net),
                fees=fees,
                impact=impact,
                rounding=rounding,
                debit=debit,
                ratio=float(net / before) if before else 0.0,
                hit=bool(
                    before and not bad and not counts["lost"] and net >= before * GOAL
                ),
                uncertain=bad,
                balances={k: float(a.cash) for k, a in funds.items()},
                **counts,
            )
        )
    daily = [
        math.fsum(day) for day in zip(*(a.daily for a in funds.values()), strict=True)
    ]
    summary = summarize(weeks, trades, daily)
    summary.update(
        initial=float(BUDGET),
        fees=math.fsum(row["fees"] for row in weeks),
        impact=math.fsum(row["impact"] for row in weeks),
        rounding=math.fsum(row["rounding"] for row in weeks),
        maximum_positions=max(row["entries"] for row in weeks),
        total_debit=math.fsum(row["debit"] for row in weeks),
        missing_weeks=sum(row["uncertain"] or row["lost"] > 0 for row in weeks),
    )
    if (
        len(daily) != n * 7
        or summary["maximum_positions"] > 8
        or not math.isclose(
            summary["net"], summary["gross"] - summary["cost"], abs_tol=1e-7
        )
    ):
        raise ArithmeticError("Incomplete or inconsistent book")
    return {
        "summary": summary,
        "weeks": weeks,
        "trades": trades,
        "daily": daily,
        "venues": {k: float(a.cash) for k, a in funds.items()},
    }

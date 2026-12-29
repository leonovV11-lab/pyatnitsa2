"""Precommitted orders, one cash balance per policy, and settled daily evidence."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from research_launch_day_features import Context
from research_launch_day_input import post
from research_launch_day_model import POLICIES, Forecast, decide, training
from research_launch_day_source import STEP
from research_launch_day_trade import (
    BASE,
    HEAVY,
    SCALE,
    Route,
    Settlement,
    lots,
    marks,
    optimistic,
    potential,
    settle,
)
from research_launch_panel import MSK

forecast_columns = (
    "tick",
    "asset",
    "signal_price",
    "turnover",
    "reserve",
    "initial_net",
    "net",
    "p_fill",
    "initial_win",
    "p_win",
    "p_up",
    "q10",
    "q50",
    "q90",
    "chosen",
)
OBSERVED = ("price_change", "status", "spent", "pnl", "best_exit", "best_high")
STATUSES = ("bought", "guard", "absent", "limit", "small")
ORDER_COLUMNS = (
    "policy",
    "row",
    "symbol",
    "tick",
    "signal_msk",
    "reserve",
    "status",
    "reference",
    "guard",
    "entry_end_msk",
    "price",
    "effective",
    "limit",
    "capacity",
    "units",
    "partial",
    "cost",
    "trigger_msk",
    "reason",
    "first_sale_msk",
    "last_settlement_msk",
    "left",
    "income",
    "gross",
    "fee",
    "drag",
    "pnl",
)
FILL_COLUMNS = (
    "policy",
    "row",
    "symbol",
    "side",
    "bar",
    "settled_msk",
    "units",
    "raw",
    "effective",
    "capacity",
    "cash",
)


def stamp(t: int):
    return datetime.fromtimestamp(int(t) * 300, MSK).isoformat(timespec="minutes")


def coverage(p: Context, z: Route):
    """Two favourable envelopes and the finite amount of eligible liquidity.

    At most 16 distinct orders per block. Each one has a fixed external cap,
    turnover/1000, even if past profits have made the account very large.
    Ignore total capital, common cash, and missing exit volume for this dollar cap.
    """
    upper, wide = optimistic(z)

    def money(price, net):
        sale = z.costs.sell if net else 1.0
        buy = z.costs.buy if net else 1.0
        gain = (
            np.divide(
                price * sale,
                z.quoted * buy,
                out=np.zeros_like(price),
                where=z.status == "ready",
            )
            - 1
        )
        return float(np.sort(np.maximum(0, gain) * p.turnover * 0.001)[-16:].sum())

    return {
        "upper": upper,
        "wide": wide,
        "max_cash": money(z.prices.max(1), True),
        "max_cash_wide": money(z.high, True),
        "max_cash_no_cost": money(z.high, False),
    }


class Book:
    def __init__(self, name: str, start: int):
        if name not in POLICIES or start % STEP:
            raise ValueError("unknown policy or time")
        self.name = name
        self.next = start
        self.cash = 1000.0
        self.equity: list[float] = [self.cash]
        self.fills: list[dict] = []
        self.orders: list[dict] = []

    def record(self, p, z, r, j, offset):
        tick = p.tick
        i = offset + int(j)
        c = z.costs
        s = p.names[p.ids[j]]

        def fill(t, side, units, price, limit):
            units, price, limit = map(float, (units, price, limit))
            if side != "writeoff" and not 0 < units <= limit:
                raise ArithmeticError("bad fill amount")
            value = price * (1 + c.impact if side == "buy" else 1 - c.impact)
            amount = units * value * (-(1 + c.fee) if side == "buy" else 1 - c.fee)
            self.fills.append(
                dict(
                    zip(
                        FILL_COLUMNS,
                        (
                            self.name,
                            i,
                            s,
                            side,
                            int(t),
                            stamp(t + 1),
                            units,
                            price,
                            value,
                            limit,
                            amount,
                        ),
                        strict=True,
                    )
                )
            )

        ok = bool(r.filled[j])
        last = 0
        if ok:
            fill(tick + c.lag, "buy", r.units[j], z.quoted[j], z.capacity[j])
            for k, units in enumerate(r.sold[j]):
                if units > 0:
                    last = tick + z.due[j] + k
                    fill(last, "sell", units, z.prices[j, k], z.volume[j, k])
            if r.left[j] > 0:
                last = tick + z.due[j] + 5
                fill(last, "writeoff", r.left[j], 0.0, 0.0)
            if not tick + c.lag < last < tick + STEP:
                raise ArithmeticError("unsettled exit")
        self.orders.append(
            dict(
                zip(
                    ORDER_COLUMNS,
                    (
                        self.name,
                        i,
                        s,
                        tick,
                        stamp(tick),
                        r.reserve[j],
                        r.status[j],
                        p.prices[j],
                        z.guard[j] if np.isfinite(z.guard[j]) else "",
                        stamp(tick + c.lag + 1) if ok else "",
                        z.quoted[j],
                        z.buy[j],
                        p.prices[j] * 1.005,
                        z.capacity[j],
                        r.units[j],
                        int(
                            ok
                            and r.units[j]
                            < lots(
                                np.array([r.reserve[j] / (z.quoted[j] * z.costs.buy)])
                            )[0]
                            / SCALE
                        ),
                        r.cost[j],
                        stamp(tick + z.trigger[j] + 1) if ok else "",
                        z.reason[j] if ok else "",
                        stamp(tick + z.due[j]) if ok else "",
                        stamp(last + 1) if ok else "",
                        r.left[j],
                        r.income[j],
                        r.gross[j],
                        r.fee[j],
                        r.drag[j],
                        r.pnl[j],
                    ),
                    strict=True,
                )
            )
        )

    def advance(
        self,
        p: Context,
        z: Route,
        r: Settlement,
        ids: np.ndarray,
        a: np.ndarray,
        offset: int,
    ):
        cash = self.cash
        if (
            p.tick != self.next
            or ids.ndim != 1
            or ids.dtype.kind not in ("i", "u")
            or len(ids) > 16
            or len(set(ids)) != len(ids)
            or (ids < 0).any()
            or (ids >= len(p.ids)).any()
            or not np.array_equal(r.reserve, p.offers(cash))
            or r.reserve[ids].sum() > 0.90 * cash + 1e-8
            or (r.reserve[ids] < z.costs.minimum).any()
            or (z.costs == HEAVY) != (self.name == "stress")
        ):
            raise ValueError("invalid decision or duplicate reservation")
        j = ids[r.filled[ids]]
        true_cost = float(r.cost[j].sum())
        pnl = float(r.pnl[j].sum())
        if true_cost > cash * 0.90 + 1e-8 or pnl > cash * optimistic(z)[0] + 1e-7:
            raise ArithmeticError("liquidity or hindsight bound violated")
        for k in ids:
            self.record(p, z, r, k, offset)
        curve = np.full(STEP, cash)
        if len(j):
            curve += marks(z, r, a, j).sum(axis=1)
        self.cash = cash + pnl
        if not (
            np.isfinite(curve).all()
            and (curve > 0).all()
            and math.isclose(self.cash, float(curve[-1]), rel_tol=1e-12, abs_tol=1e-8)
        ):
            raise ArithmeticError("invalid account marks")
        self.equity.extend(curve.tolist())
        self.next += STEP
        return {
            "start": cash,
            "end": self.cash,
            "signals": len(ids),
            "bought": len(j),
            "won": int(np.count_nonzero(r.pnl[j] > 0)),
            "spent": true_cost,
            "gross": float(r.gross[j].sum()),
            "fee": float(r.fee[j].sum()),
            "drag": float(r.drag[j].sum()),
            "pnl": pnl,
            "written_off": int((r.left[j] > 0).sum()),
        }


def columns(p: Context, f: Forecast, r: Settlement, orders):
    n = len(p.ids)
    selected = np.zeros(n, np.uint8)
    for bit, k in enumerate(POLICIES):
        selected[orders[k]] |= 1 << bit
    key = np.full(n, len(STATUSES), np.uint8)
    for j, tag in enumerate(STATUSES):
        key[r.status == tag] = j
    if (key == len(STATUSES)).any():
        raise ValueError("unknown status")
    return dict(
        zip(
            forecast_columns,
            (
                np.full(n, p.tick, np.int32),
                p.ids.astype(np.int32),
                p.prices,
                p.turnover,
                r.reserve,
                f.raw,
                f.net,
                f.fill,
                f.initial_win,
                f.win,
                f.up,
                *f.bands.T,
                selected,
            ),
            strict=True,
        )
    ), key


def next_block(x, i, p, model, books, offset):
    # No future fields are supplied to prediction, sizing or allocation.
    capitals = {k: b.cash for k, b in books.items()}
    amounts = p.offers(capitals["adjusted"])
    f = model.predict(p, amounts)
    orders = decide(p, f, capitals)

    path, a = post(x, i, p, BASE)
    slow, _ = post(x, i, p, HEAVY)
    outcome = settle(path, amounts)
    fields, kinds = columns(p, f, outcome, orders)
    rows = {
        **fields,
        "price_change": path.price_return,
        "status": kinds,
        "spent": outcome.cost,
        "pnl": outcome.pnl,
        "best_exit": potential(path, path.prices.max(1)),
        "best_high": potential(path, path.high),
    }
    info = {
        **p.meta,
        "market_time": stamp(p.tick),
        **coverage(p, path),
        **{"stress_" + k: v for k, v in coverage(p, slow).items()},
        "raw_positive": int((f.raw > 0).sum()),
        "adjusted_positive": int((f.net > 0).sum()),
    }
    for k in POLICIES:
        rule = slow if k == "stress" else path
        out = outcome if k == "adjusted" else settle(rule, p.offers(capitals[k]))
        book = books[k].advance(p, rule, out, orders[k], a, offset)
        info.update({k + "_" + field: value for field, value in book.items()})
    return training(p, path, outcome), info, rows

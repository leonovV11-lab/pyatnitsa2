"""One cash-constrained portfolio over all time-aligned Binance signals."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import floor, isfinite

import numpy as np

from pressure_policy import DAY, FEE, IMPACT, MSK, UNIT, WEEK
from research_crossspot_signals import (
    BUY,
    END,
    LOSS,
    SELL,
    START,
    Forecast,
    Idea,
    Realised,
    Sample,
    stats,
)


@dataclass(slots=True, frozen=True)
class Candidate:
    idea: Idea
    forecast: Forecast
    outcome: Realised


def run_daily(records: list[tuple[Idea, Realised]], start: int = START, end: int = END):
    """Re-fit once before the day's decisions. No same-day completed labels."""
    if (start + MSK) % DAY or (end - start) % DAY or end <= start:
        raise ValueError("unaligned day")
    evidence: dict[tuple[int, int], list[Sample]] = defaultdict(list)
    today: dict[int, list[tuple[Idea, Realised]]] = defaultdict(list)
    for idea, outcome in sorted(records, key=lambda r: (r[0].stamp, r[0].asset)):
        if not (0 <= idea.group < 8 and idea.stamp % 60 == 0):
            raise ValueError("unknown signal group or clock")
        if start <= idea.stamp < end:
            today[(idea.stamp + MSK) // DAY].append((idea, outcome))
        if outcome.filled:
            if (
                outcome.entry_at != idea.stamp + 60
                or outcome.exit_at <= outcome.entry_at
            ):
                raise ValueError("exit must follow entry")
            # The exit minute must itself close before its outcome can train a later model.
            known = outcome.exit_at + 60
            evidence[(known + MSK) // DAY, idea.group].append(
                Sample(known, outcome.gross, outcome.net)
            )
    data = []
    models = []
    for stamp in range(start, end, DAY):
        day = (stamp + MSK) // DAY
        forecasts = []
        for group in range(8):
            samples = [s for j in range(day - 28, day) for s in evidence[j, group]]
            f = stats(samples, stamp)
            forecasts.append(f)
            models.append(
                {"day": stamp, "group": group, **asdict(f), "accepted": f.accepted}
            )
        for item, result in today[day]:
            data.append(Candidate(item, forecasts[item.group], result))
    return data, models


def priority(idea: Idea, forecast: Forecast):
    score = forecast.adjusted if forecast.adjusted is not None else -float("inf")
    return (-score, -idea.taker, idea.asset)


@dataclass(slots=True)
class Active:
    choice: Candidate
    units: float
    cost: float

    def mark(self, t: int) -> float:
        out = self.choice.outcome
        if t == out.entry_at:
            return self.units * out.raw_buy * SELL
        return self.units * out.marks[(t - out.entry_at) // 60 - 1]

    def close(self) -> dict:
        x = self.choice.outcome
        gross = self.units * (x.raw_sell - x.raw_buy)
        impact = self.units * (x.raw_sell + x.raw_buy) * IMPACT
        fee = self.units * (x.raw_buy * (1 + IMPACT) + x.raw_sell * (1 - IMPACT)) * FEE
        pnl = self.units * x.raw_sell * SELL - self.cost
        if abs((gross - impact - fee) - pnl) > 1e-8:
            raise ArithmeticError("fee attribution mismatch")
        f = self.choice.forecast
        return {
            "asset": self.choice.idea.asset,
            "stamp": self.choice.idea.stamp,
            "entry_at": x.entry_at,
            "exit_at": x.exit_at,
            "exit": x.status,
            "quantity": self.units,
            "buy_mid": x.raw_buy,
            "sell_mid": x.raw_sell,
            "cost": self.cost,
            "gross": gross,
            "fees": fee,
            "impact": impact,
            "pnl": pnl,
            "net_pct": 100 * pnl / self.cost,
            "p_win": f.p_win,
            "expected": f.mean,
        }


def size(
    item: Idea,
    mid: float,
    free: float,
    equity: float,
    remaining: float,
    held: list[Active],
    at: int,
):
    """Both correlated and stop loss tests must pass on the same remaining risk budget."""
    if min(mid, free, equity, remaining) <= 0 or len(held) >= 16:
        return 0.0
    deployed = sum(p.cost for p in held)
    common = sum(max(p.cost, p.mark(at)) for p in held)
    cap = min(
        free,
        0.2 * equity,
        0.001 * item.turnover,
        0.003 * equity / LOSS,
        remaining / LOSS - deployed,
        remaining / 0.05 - common,
    )
    units = floor(UNIT * max(0.0, cap) / (mid * BUY)) / UNIT
    if units * mid * (1 + IMPACT) < 10:
        return 0.0
    return units


@dataclass(slots=True)
class Book:
    nav: np.ndarray
    cash: np.ndarray
    active: np.ndarray
    states: list[str]
    trades: list[dict]
    days: list[dict]
    weeks: list[dict]
    summary: dict


def periods(
    nav: np.ndarray,
    active: np.ndarray,
    buys: list[int],
    start: int,
    end: int,
    period: int,
) -> list[dict]:
    counts = Counter((t - start) // period for t in buys)
    out = []
    for i, stamp in enumerate(range(start, end, period)):
        a = (stamp - start) // 60
        b = a + period // 60
        values = nav[a : b + 1]
        change = float(values[-1] - values[0])
        out.append(
            {
                "stamp": stamp,
                "start_nav": float(values[0]),
                "end_nav": float(values[-1]),
                "pnl": change,
                "return_pct": 100 * change / float(values[0]),
                "entries": counts[i],
                "open": int(active[b]),
                "drawdown_pct": float(
                    (values / np.maximum.accumulate(values) - 1).min() * 100
                ),
                "hit": bool(values[-1] >= 1.05 * values[0]),
            }
        )
    return out


def portfolio(
    data: list[Candidate], *, gate: bool, start: int = START, end: int = END
) -> Book:
    if start >= end or (start + MSK) % DAY or (end - start) % WEEK:
        raise ValueError("need whole weeks")
    keys = set()
    decisions: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(data):
        x = c.idea
        key = (x.stamp, x.asset)
        if (
            key in keys
            or x.stamp % 60
            or not start <= x.stamp < end
            or not 0 < x.reference
            or not isfinite(x.turnover)
        ):
            raise ValueError("invalid, duplicate or off-grid signal")
        if c.outcome.filled:
            p = c.outcome
            if (
                p.entry_at != x.stamp + 60
                or p.exit_at <= p.entry_at
                or p.exit_at > end
                or p.exit_at % 60
                or len(p.marks) * 60 != p.exit_at - p.entry_at
                or p.raw_buy <= 0
                or p.raw_sell < 0
                or not all(
                    isfinite(a) and a >= 0 for a in (p.raw_buy, p.raw_sell, *p.marks)
                )
            ):
                raise ValueError("invalid execution trace")
        keys.add(key)
        decisions[x.stamp].append(i)

    states = [""] * len(data)
    active: dict[str, Active] = {}
    pending: list[int] = []
    trades = []
    purchases = []
    free = 1000.0
    allowance = 0.0
    minutes = (end - start) // 60
    nav = np.zeros(minutes + 1)
    cash = np.zeros_like(nav)
    slots = np.zeros(minutes + 1, dtype=np.int16)
    for n, t in enumerate(range(start, end + 1, 60)):
        # Record the prior close before fills at this minute. It is the only
        # basis used for reporting day/week changes and fixing the day budget.
        nav[n] = free + sum(p.mark(t) for p in active.values())
        cash[n] = free
        slots[n] = len(active)
        if (t - start) % DAY == 0:
            allowance = 0.015 * float(nav[n])
        if t == end:
            # An unsaleable final balance was already marked at zero.
            for p in active.values():
                if (
                    p.choice.outcome.status != "writeoff"
                    or p.choice.outcome.exit_at != end
                    or p.mark(t) != 0
                ):
                    raise ArithmeticError("unpriced closing assets")
                trades.append(p.close())
            break
        for symbol in tuple(active):
            pos = active[symbol]
            if pos.choice.outcome.exit_at == t:
                trade = pos.close()
                free += pos.cost + trade["pnl"]
                allowance -= max(0.0, -trade["pnl"])
                trades.append(trade)
                del active[symbol]
        for i in pending:
            c = data[i]
            x, out = c.idea, c.outcome
            if not out.filled:
                states[i] = out.status
                continue
            if x.asset in active:
                raise ArithmeticError("duplicate holding")
            equity = free + sum(p.mark(t) for p in active.values())
            qty = size(
                x, out.raw_buy, free, equity, allowance, list(active.values()), t
            )
            if qty <= 0:
                states[i] = "budget"
                continue
            cost = qty * out.raw_buy * BUY
            free -= cost
            if free < -1e-8:
                raise ArithmeticError("overdrawn")
            active[x.asset] = Active(c, qty, cost)
            purchases.append(t)
            states[i] = "bought"
        pending = []
        # Freeze order before any next-minute price/availability information.
        for i in sorted(
            decisions.get(t, ()), key=lambda j: priority(data[j].idea, data[j].forecast)
        ):
            c = data[i]
            # The 31-minute restriction applies to the fill, one minute after a decision.
            if t + 60 >= end - 31 * 60:
                states[i] = "boundary"
            elif gate and not c.forecast.accepted:
                states[i] = (
                    "insufficient"
                    if c.forecast.count < 30 or c.forecast.days < 20
                    else "no_edge"
                )
            elif c.idea.asset in active:
                states[i] = "held"
            else:
                pending.append(i)

    if (
        not np.isfinite(nav).all()
        or nav.min() <= 0
        or any(not s for s in states)
        or pending
        or len(trades) != len(purchases)
        or len(trades) != states.count("bought")
        or abs(1000 + sum(t["pnl"] for t in trades) - nav[-1]) > 1e-6
    ):
        raise ArithmeticError("incomplete reconciliation")
    trades.sort(key=lambda x: (x["entry_at"], x["asset"]))
    days = periods(nav, slots, purchases, start, end, DAY)
    weeks = periods(nav, slots, purchases, start, end, WEEK)
    wins = sum(1 for trade in trades if trade["pnl"] > 0)
    summary = {
        "ideas": len(data),
        "reasons": dict(Counter(states)),
        "purchases": len(trades),
        "winning_trades": wins,
        "win_rate": wins / len(trades) if trades else None,
        "opening": 1000.0,
        "ending": float(nav[-1]),
        "return_pct": 100 * (float(nav[-1]) / 1000.0 - 1),
        "worst_drawdown_pct": float((nav / np.maximum.accumulate(nav) - 1).min() * 100),
        "peak_positions": int(slots.max()),
        "peak_invested_pct": float((1 - cash / nav).max() * 100),
        "weeks": len(weeks),
        "wins_5pct": sum(r["hit"] for r in weeks),
        "profitable_weeks": sum(r["pnl"] > 0 for r in weeks),
        "idle_weeks": sum(r["entries"] == 0 and r["pnl"] == 0 for r in weeks),
        "best_week_pct": max(r["return_pct"] for r in weeks),
        "worst_week_pct": min(r["return_pct"] for r in weeks),
        **{
            k: sum(r[k] for r in trades)
            for k in ("fees", "impact", "gross", "pnl", "cost")
        },
    }
    return Book(nav, cash, slots, states, trades, days, weeks, summary)

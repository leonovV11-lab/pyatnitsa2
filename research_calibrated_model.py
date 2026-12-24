"""Walk-forward calibration of net spot outcomes. One independent source panel per week."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from decimal import Decimal as D

import numpy as np

from research_breadth_cash import round_order
from research_forecast_data import FIRST, WEEK
from research_forecast_model import leverage
from research_relay_cash import Cases

WINDOW = 104
HALF_LIFE = 26
SHRINK = 26
MIN_WEEKS = 26
UPSIDE_CAP = 0.30
CORE = ("all",)
Key = tuple[str | int, ...]


def unit_net(entry: float, exit_price: float) -> float:
    """Net return for a filled unit. Quantity cancels. The full cash book checks tradability."""
    if not all(math.isfinite(q) and q > 0 for q in (entry, exit_price)):
        raise ValueError("Invalid round trip")
    c = Cases["base"]
    buy = round_order(D(str(entry)) * (1 + c.impact), True) * (1 + c.fee)
    sell = round_order(D(str(exit_price)) * (1 - c.impact), False) * (1 - c.fee)
    return float((sell - buy) / buy)


def liquid(r: dict) -> bool:
    return (
        r["volume"] is not None
        and r["volume"] >= 500_000
        and r["volume28"] is not None
        and r["volume28"] >= 2_000_000
    )


@dataclass(frozen=True, slots=True)
class Profile:
    risk: int
    regime: int
    band: int
    setup: int

    def peers(self, name: str) -> tuple[Key, ...]:
        return (
            ("regime", self.risk, self.regime),
            ("band", self.risk, self.band),
            ("setup", self.risk, self.setup),
            ("asset", name),
        )


def profile(r: dict) -> Profile:
    """Cut points fixed before the replay. No dependence on fills or the next candle."""
    if r["asof"] != r["stamp"] - 1 or r["p_net"] is None or not 0 <= r["p_net"] <= 1:
        raise ValueError("Not an as-of forecast")
    v = r["volatility"]
    risk = -1 if v is None else sum(v >= bound for bound in (0.015, 0.07, 0.14))
    regime = int(r["breadth"] > 0) + int(r["btc28_factor"] > 0)
    band = (
        4
        if r.get("legacy_top", False)
        else sum(r["p_net"] >= bound for bound in (0.45, 0.55, 0.60))
    )
    setup = (
        -1
        if v is None
        else 4 * int(liquid(r))
        + 2 * int(r["momentum7"] > 0)
        + int(r["turnover_change"] > 0)
    )
    return Profile(risk, regime, band, setup)


@dataclass(frozen=True, slots=True)
class Datum:
    stamp: int
    cohort: Profile
    name: str
    raw: float | None
    net: float


def fill_sample(r: dict, entry: float | None, exit_price: float | None) -> Datum | None:
    if r["venue"] != "binance":
        raise ValueError("Calibration must use one source only")
    if entry is None or r["p_net"] is None or leverage(r["symbol"]):
        return None
    if not math.isfinite(entry) or entry <= 0:
        raise ValueError("Invalid entry")
    ret = unit_net(entry, exit_price) if exit_price is not None else -1.0
    change = exit_price / entry - 1 if exit_price is not None else None
    return Datum(r["stamp"], profile(r), r["symbol"], change, ret)


@dataclass
class History:
    weeks: deque[tuple[int, tuple[Datum, ...]]] = field(
        default_factory=lambda: deque(maxlen=WINDOW)
    )

    def add(self, stamp: int, points: list[Datum]):
        if (
            (stamp - FIRST) % WEEK
            or (self.weeks and self.weeks[-1][0] + WEEK != stamp)
            or len({p.name for p in points}) != len(points)
            or any(
                p.stamp != stamp
                or not math.isfinite(p.net)
                or p.net < -1
                or (
                    p.raw is not None
                    and (
                        not math.isfinite(p.raw) or p.raw <= -1 or p.net > p.raw + 1e-12
                    )
                )
                or (p.raw is None and p.net != -1)
                for p in points
            )
        ):
            raise ValueError("Invalid, repeated or nonconsecutive outcome")
        self.weeks.append((stamp, tuple(points)))


@dataclass(frozen=True)
class Component:
    indices: np.ndarray
    mass: np.ndarray
    probabilities: np.ndarray
    by_week: np.ndarray
    pnl: np.ndarray
    support: int
    effective: float


@dataclass
class Context:
    stamp: int
    first: int
    last: int
    n: int
    membership: dict[Key, list[int]]
    raw: np.ndarray
    net: np.ndarray
    calendar: np.ndarray
    decay: np.ndarray
    cache: dict[Key, Component | None] = field(default_factory=dict)

    def lookup(self, key: Key) -> Component | None:
        if key not in self.cache:
            self.cache[key] = self.component(key)
        return self.cache[key]

    def component(self, key: Key) -> Component | None:
        """Normalize within cohort-week, then over time. Treat an unpriced exit as lost for EV only."""
        where = self.membership.get(key)
        if not where:
            return None
        idx = np.array(where, dtype=np.intp)
        week = self.calendar[idx]
        count = np.bincount(week, minlength=self.n)
        weights = self.decay * (count > 0)
        weights = weights / weights.sum()
        pay = np.minimum(self.net[idx], UPSIDE_CAP)
        pnl = np.bincount(
            week, weights=pay * weights[week] / count[week], minlength=self.n
        )
        good = idx[np.isfinite(self.raw[idx])]
        if not len(good):
            return None
        active = self.calendar[good]
        seen = np.bincount(active, minlength=self.n)
        days = self.decay * (seen > 0)
        days = days / days.sum()
        mass = days[active] / seen[active]
        raw = self.raw[good]
        probs = np.array(
            [mass[raw > 0].sum(), mass[raw == 0].sum(), mass[self.net[good] > 0].sum()]
        )
        return Component(
            good,
            mass,
            probs,
            weights,
            pnl,
            int(np.count_nonzero(seen)),
            1 / float(days @ days),
        )


def fit_context(history: History, stamp: int) -> Context:
    """One fully unused calendar week separates the last outcome from the decision."""
    if (
        len(history.weeks) < MIN_WEEKS
        or len(history.weeks) > WINDOW
        or history.weeks[-1][0] != stamp - 2 * WEEK
        or history.weeks[0][0] != stamp - (len(history.weeks) + 1) * WEEK
    ):
        raise ValueError("Incomplete, stale or look-ahead history")
    n = len(history.weeks)
    group: dict[Key, list[int]] = defaultdict(list)
    data = [(k, p) for k, (_, week) in enumerate(history.weeks) for p in week]
    data.sort(key=lambda pair: pair[1].raw if pair[1].raw is not None else math.inf)
    for j, (_, item) in enumerate(data):
        group[CORE].append(j)
        group[("risk", item.cohort.risk)].append(j)
        for key in item.cohort.peers(item.name):
            group[key].append(j)
    result = Context(
        stamp,
        history.weeks[0][0],
        history.weeks[-1][0],
        n,
        group,
        np.array([p.raw for _, p in data], dtype=float),
        np.array([p.net for _, p in data], dtype=float),
        np.array([k for k, _ in data], dtype=np.intp),
        np.exp2((np.arange(n) - (n - 1)) / HALF_LIFE),
    )
    prior = result.lookup(CORE)
    if prior is None or prior.support < MIN_WEEKS:
        raise ValueError("Insufficient observed calendar weeks")
    return result


def _mix(
    c: Context, f: Profile, name: str
) -> tuple[list[tuple[float, Component]], Component, int, int]:
    prior = c.lookup(CORE)
    if prior is None:
        raise ValueError("Empty prior")
    risk = c.lookup(("risk", f.risk))
    share = 0.0 if risk is None else risk.effective / (risk.effective + 8.0)
    peers = [c.lookup(k) for k in f.peers(name)]
    pieces = []
    for b in peers:
        if b is not None:
            pieces.append((0.25 * b.effective / (b.effective + SHRINK), b))
    left = 1.0 - math.fsum(w for w, _ in pieces)
    if risk is not None:
        pieces.append((left * share, risk))
    pieces.append((left * (1.0 - share), prior))
    band = peers[1]
    return pieces, prior, (risk.support if risk else 0), (band.support if band else 0)


def _error(contributions: np.ndarray) -> float:
    """Approximate uncertainty for an empirical mean with correlated weekly outcomes."""
    long = float(contributions @ contributions)
    for lag in (1, 2, 3):
        long += 2 * (1 - lag / 4) * float(contributions[lag:] @ contributions[:-lag])
    return math.sqrt(max(0.0, long))


def estimate(ctx: Context, r: dict) -> dict:
    if ctx.stamp != r["stamp"] or ctx.last != r["stamp"] - 2 * WEEK:
        raise ValueError("Stale or future forecast")
    base = {
        "first_label": ctx.first,
        "last_label": ctx.last,
        "eligible": False,
        "reason": "no_quote",
        "rank": None,
        "p_net": None,
        "p_up": None,
        "p_down": None,
        "p_flat": None,
        "prior_net": None,
        "low": None,
        "median": None,
        "high": None,
        "mean": None,
        "se": None,
        "edge": None,
        "direction": None,
        "risk_weeks": 0,
        "band_weeks": 0,
        "risk": None,
        "regime": None,
        "band": None,
        "setup": None,
    }
    if r["p_net"] is None:
        return base
    f = profile(r)
    pieces, prior, risk_n, band_n = _mix(ctx, f, r["symbol"])
    p = np.zeros(3)
    mass = np.zeros(len(ctx.raw))
    by_week = np.zeros(ctx.n)
    pnl = np.zeros(ctx.n)
    for w, b in pieces:
        mass[b.indices] += w * b.mass
        p += w * b.probabilities
        by_week += w * b.by_week
        pnl += w * b.pnl
    cdf = np.cumsum(mass)
    if not math.isclose(float(cdf[-1]), 1, abs_tol=1e-9) or p[2] > p[0] + 1e-10:
        raise ArithmeticError("Inconsistent calibrated probabilities")
    low, mid, high = map(
        float, ctx.raw[np.searchsorted(cdf, np.array([0.1, 0.5, 0.9]) * cdf[-1])]
    )
    up, flat, win = map(float, np.clip(p, 0.0, 1.0))
    flat = min(flat, 1.0 - up)
    down = 1.0 - up - flat
    mu = float(pnl.sum())
    se = _error(pnl - mu * by_week)
    edge = mu - se
    direction = ("up", "down", "flat")[int(np.argmax([up, down, flat]))]
    reason = next(
        (
            why
            for fail, why in (
                (f.risk < 0, "cold"),
                (leverage(r["symbol"]), "leveraged"),
                (not liquid(r), "liquidity"),
                (risk_n < MIN_WEEKS, "history"),
                (edge <= 0, "edge"),
            )
            if fail
        ),
        "candidate",
    )
    return {
        "first_label": ctx.first,
        "last_label": ctx.last,
        "eligible": reason == "candidate",
        "reason": reason,
        "rank": edge / max(0.01, -low) if reason in ("edge", "candidate") else None,
        "p_net": min(win, up),
        "p_up": up,
        "p_down": down,
        "p_flat": flat,
        "prior_net": float(prior.probabilities[2]),
        "low": low,
        "median": mid,
        "high": high,
        "mean": mu,
        "se": se,
        "edge": edge,
        "direction": direction,
        "risk_weeks": risk_n,
        "band_weeks": band_n,
        "risk": f.risk,
        "regime": f.regime,
        "band": f.band,
        "setup": f.setup,
    }

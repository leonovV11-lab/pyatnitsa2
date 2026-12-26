"""Stateless V3 pressure features and sizing. No IO, credentials, or orders."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import floor, isfinite, sqrt
from statistics import fmean, stdev

import numpy as np

DAY = 86400
WEEK = 7 * DAY
MSK = 3 * 3600
HORIZON = 6 * 3600
STEP = 1800
FEE = 0.002
IMPACT = 0.0015
UNIT = 100_000_000


def validate_decision(at: int) -> None:
    if at < 0 or at % STEP:
        raise ValueError("use aligned half-hour decisions")


def valid_arrays(bars: np.ndarray) -> np.ndarray:
    o, h, low, c, v = np.moveaxis(bars, -1, 0)
    return (
        np.isfinite(bars).all(axis=-1)
        & (v > 0)
        & (low > 0)
        & (h >= np.maximum(o, c))
        & (low <= np.minimum(o, c))
    )


def calculate(bars: np.ndarray, btc: np.ndarray) -> dict[str, np.ndarray]:
    """Shape (..., 48, 5), OHLCV in ascending time order, end exclusive."""
    if bars.shape[-2:] != (48, 5) or bars.shape != btc.shape:
        raise ValueError("need matching four-hour OHLCV windows")
    valid = np.asarray(valid_arrays(bars).all(axis=-1) & valid_arrays(btc).all(axis=-1))
    # Invalid windows never pass, even if a derived ratio would otherwise be finite.
    o, h, low, c, v = np.moveaxis(np.where(valid[..., None, None], bars, 1.0), -1, 0)
    index = np.where(valid[..., None, None], btc, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = c[..., -1]
        one = ref / o[..., -12] - 1
        fast = ref / o[..., -3] - 1
        btc1 = index[..., -1, 3] / index[..., -12, 0] - 1
        btc4 = index[..., -1, 3] / index[..., 0, 0] - 1
        turnover = c * v
        prior = turnover[..., -39:-3].sum(axis=-1) / 12
        recent = turnover[..., -3:].sum(axis=-1)
        activity = recent / prior
        width = h - low
        location = np.divide(
            2 * c - h - low, width, out=np.zeros_like(width), where=width > 0
        )
        flow = np.sum((turnover * location)[..., -3:], axis=-1) / recent
        tight = width[..., -12:-3].mean(axis=-1) <= width[..., :36].mean(axis=-1)
        top = h[..., :45].max(axis=-1)
        base = low[..., :45].min(axis=-1)
        level = (ref - base) / (top - base)
        tr = np.maximum(h[..., -14:], c[..., -15:-1]) - np.minimum(
            low[..., -14:], c[..., -15:-1]
        )
        distance = np.clip(1.5 * tr.mean(axis=-1) / ref, 0.016, 0.045)
        volatility = h.max(axis=-1) / low.min(axis=-1) - 1
        pressure = flow * np.log1p(activity)
    liquid = turnover.sum(axis=-1) >= 500_000
    regime = (btc1 > -0.01) & (btc4 > -0.025)
    relative = (one >= -0.012) & (one <= 0.016) & (one >= btc1 - 0.0015)
    impulse = (fast >= 0) & (fast <= 0.007) & (activity >= 1.15) & (flow >= 0.15)
    setup = tight & (level >= 0.55) & (level <= 1.02) & (ref <= top * 1.001)
    eligible = (
        valid & liquid & regime & relative & impulse & setup & np.isfinite(pressure)
    )
    return {
        "valid": valid,
        "liquid": liquid,
        "regime": regime,
        "relative": relative,
        "impulse": impulse,
        "setup": setup,
        "eligible": eligible,
        "reference": ref,
        "pressure": pressure,
        "distance": distance,
        "turnover": recent,
        "btc4": btc4,
        "excess": one - btc1,
        "volatility": volatility,
    }


@dataclass(frozen=True)
class Entry:
    price: float
    stop: float
    tp1: float
    tp2: float
    turnover: float


@dataclass(frozen=True)
class Pressure:
    decision_at: int
    pair: str
    reference: float
    pressure: float
    distance: float
    turnover: float
    eligible: bool
    regime_key: int

    def idea(self) -> Entry:
        if not self.eligible:
            raise ValueError("ineligible pressure setup")
        p, d = self.reference, self.distance
        return Entry(p, p * (1 - d), p * (1 + 1.5 * d), p * (1 + 3 * d), self.turnover)


def assemble(bars: np.ndarray, btc: np.ndarray, at: int, pair: str) -> Pressure:
    validate_decision(at)
    if bars.shape != (48, 5) or not re.fullmatch(r"[A-Z0-9]{2,18}/USDT", pair):
        raise ValueError("expected one closed spot USDT window")
    row = calculate(bars, btc)
    key = 2 * int(row["btc4"] > 0) + int(row["volatility"] >= 0.03)
    return Pressure(
        int(at),
        pair,
        float(row["reference"]),
        float(row["pressure"]),
        float(row["distance"]),
        float(row["turnover"]),
        bool(row["eligible"]),
        key,
    )


def bounds(idea: Entry, fee: float, impact: float = 0.0) -> tuple[float, float]:
    """Price paid (including buy impact, before buy fee) giving net reward/risk >= 1."""
    mean_sale = (idea.tp1 + idea.tp2) / 2
    ceiling = (mean_sale + idea.stop) * (1 - fee) * (1 - impact) / (2 * (1 + fee))
    return max(idea.stop, idea.price * 0.995), min(idea.price * 1.003, ceiling)


def fresh_plan(
    idea: Entry, bid: float, ask: float, fee: float, impact: float = 0.0
) -> bool:
    if not all(
        map(
            isfinite, (bid, ask, fee, impact, idea.price, idea.stop, idea.tp1, idea.tp2)
        )
    ):
        return False
    if not (
        0 < idea.stop < idea.price < idea.tp1 < idea.tp2
        and 0 <= fee < 1
        and 0 <= impact < 1
    ):
        return False
    low, high = bounds(idea, fee, impact)
    return idea.stop < bid <= ask <= bid * 1.003 and low <= ask <= high


@dataclass(frozen=True)
class Interest:
    matured_at: int
    net: float
    tp1: bool
    tp2: bool
    stop: bool


@dataclass(frozen=True)
class Stats:
    n: int
    days: int
    mean: float
    se: float
    p_win: float
    p_tp1: float
    p_tp2: float
    p_stop: float

    @property
    def adjusted(self) -> float:
        return self.mean - self.se


def outcome_stats(samples: Iterable[Interest], week: int) -> Stats:
    groups: dict[int, list[Interest]] = defaultdict(list)
    for x in samples:
        if week - 26 * WEEK <= x.matured_at < week - DAY and isfinite(x.net):
            groups[(x.matured_at + MSK) // DAY].append(x)
    days = len(groups)
    if not days:
        return Stats(0, 0, 0.0, float("inf"), 0.0, 0.0, 0.0, 0.0)
    means = [fmean(s.net for s in day) for day in groups.values()]
    stats = [
        fmean(fmean(getattr(s, key) for s in day) for day in groups.values())
        for key in ("tp1", "tp2", "stop")
    ]
    win = fmean(fmean(s.net > 0 for s in day) for day in groups.values())
    se = stdev(means) / sqrt(days) if days > 1 else float("inf")
    return Stats(sum(map(len, groups.values())), days, fmean(means), se, win, *stats)


def admission(stats: Stats) -> bool:
    return (
        stats.n >= 30
        and stats.days >= 20
        and isfinite(stats.adjusted)
        and stats.se >= 0
        and stats.adjusted > 0
    )


def risk_event(at: int, published: Iterable[int]) -> bool:
    return any(900 <= at - stamp < 6300 for stamp in published)


@dataclass(frozen=True)
class Exposure:
    nav: float
    free: float
    risk: float  # remaining loss budget including open risk
    slots: int
    wave: int


def allocate(entry: Entry, state: Exposure, fee: float, impact: float) -> float:
    p, sl = entry.price, entry.stop
    if not all(
        map(
            isfinite,
            (p, sl, entry.turnover, fee, impact, state.nav, state.free, state.risk),
        )
    ):
        return 0.0
    if not (
        0 < sl < p
        and 0 <= fee < 1
        and 0 <= impact < 1
        and 0 <= state.slots < 16
        and 0 <= state.wave < 2
    ):
        return 0.0
    debit = p * (1 + fee)
    at_risk = debit - sl * (1 - fee) * (1 - impact)
    cap = min(0.20 * state.nav, state.free, 0.001 * entry.turnover)
    units = floor(UNIT * min(cap / debit, min(0.003 * state.nav, state.risk) / at_risk))
    if units <= 0 or units // 2 * p / UNIT < 5:
        return 0.0
    return units / UNIT

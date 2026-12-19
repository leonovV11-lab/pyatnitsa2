"""Portfolio decisions based on the downside and frequency of gains in similar completed weeks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from research_experts_data import CLOSE, DAY, HIGH, LOW, WARM, Market, Q
from research_network_book import dispose, trade
from research_options_data import Surface, asof
from research_relay_cash import Cases
from research_spot_portfolio import BUDGET
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

BASKETS = (
    "majors",
    "efficiency",
    "follow",
    "reversal",
    "compression",
    "volume",
    "residual",
    "small",
)
N = len(BASKETS)
NEIGHBORS = 24
MEMORY = 104
WEEK = 7 * DAY
FEATURES = 10
MODES = ("index", "price", "unconditional", "late", "majors")


def _recent(p: Market, w: int) -> tuple[np.ndarray, np.ndarray]:
    if not 0 <= w < p.days // 7:
        raise ValueError("Invalid week")
    t = WARM + w * 7
    z = p.x[t - 29 : t]
    liquid = (
        np.isfinite(z[:, :, CLOSE]).all(0)
        & (z[-1, :, Q] >= 1e6)
        & (np.median(z[-28:, :, Q], axis=0) >= 3e6)
    )
    return z, liquid


def baskets(p: Market, w: int) -> np.ndarray:
    z, ok = _recent(p, w)
    prices = z[:, :, CLOSE]
    turnover = z[:, :, Q]
    btc = p.names.index("BTC")
    eth = p.names.index("ETH")
    changes = np.diff(np.log(prices), axis=0)
    vol = np.maximum(0.003, changes.std(axis=0))
    long = changes.sum(axis=0)
    week = changes[-7:].sum(axis=0)
    last = changes[-2:].sum(axis=0)
    scale = np.median(turnover[-28:], axis=0)
    burst = np.log(turnover[-3:].mean(axis=0) / scale)
    spread = np.log(z[:, :, HIGH] / z[:, :, LOW])
    tight = spread[-21:-4].mean(0) - spread[-4:].mean(0)
    beta = changes[:, btc]
    exposure = ((changes - changes.mean(0)) * (beta - beta.mean())[:, None]).mean(
        0
    ) / max(1e-6, float(beta.var()))
    # The reference cannot be an independent low-beta surprise relative to itself.
    exposure[btc] = 1.0
    specific = week - exposure * week[btc]
    out = np.zeros((N, len(p.names)))
    for i in (btc, eth):
        if ok[i]:
            out[0, i] = 0.5

    def assign(row: int, extra: np.ndarray, values: np.ndarray, seats: int):
        ids = np.flatnonzero(ok & extra & np.isfinite(values))
        rank = ids[np.argsort(-values[ids], kind="stable")[:seats]]
        out[row, rank] = 1 / seats

    assign(1, long > 0, long / vol, 4)
    assign(2, week > 0, week, 2)
    assign(3, (week < 0) & (last > 0), last - week, 4)
    assign(4, (tight > 0) & (burst > 0) & (last >= 0), tight + 0.02 * burst, 4)
    assign(5, ok, scale, 4)
    assign(6, (week > 0) & (specific > 0) & (np.abs(exposure) < 1), specific, 2)
    if ok.any():
        assign(
            7, (scale <= np.median(scale[ok])) & (week > 0) & (long > 0), long / vol, 4
        )
    return out


def context(p: Market, v: Surface, w: int, delay: int) -> np.ndarray:
    z, ok = _recent(p, w)
    anchor = [p.names.index(c) for c in ("BTC", "ETH")]
    logp = np.log(z[:, :, CLOSE])
    x = logp[:, anchor]
    d = x[-1] - x[-8]
    current, last = asof(v, p.first + w * WEEK, delay)
    rv = np.maximum(0.05, np.diff(x, axis=0).std(axis=0) * np.sqrt(365))
    breadth = (logp[-1, ok] > logp[-8, ok]).mean() if ok.any() else np.nan
    # Fixed denominators. No centering by the distribution of later observations.
    return np.array(
        [
            d[0] / 0.07,
            (x[-1, 0] - x[0, 0]) / 0.16,
            (d[1] - d[0]) / 0.05,
            np.log(rv[0] / 0.5) / 0.5,
            (breadth - 0.5) / 0.3,
            np.log(current[0] / (100 * rv[0])) / 0.5,
            np.log(current[1] / (100 * rv[1])) / 0.5,
            np.log(current[0] / last[0]) / 0.2,
            np.log(current[1] / last[1]) / 0.2,
            np.log(current[1] / current[0]) / 0.25,
        ]
    )


def _check(target: np.ndarray):
    if (
        target.ndim != 2
        or len(target) != N
        or not np.isfinite(target).all()
        or np.any(target < 0)
        or np.any(target > 0.5)
        or np.any(target.sum(1) > 1)
        or np.any(np.count_nonzero(target, axis=1) > 4)
    ):
        raise ValueError("Invalid baskets")


def labels(p: Market, w: int, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isolated outcomes for subsequent forecasts. Fixed capital, no backfilling missed entries."""
    _check(target)
    if not 0 <= w < p.days // 7 or target.shape[1] != len(p.names):
        raise ValueError("Incorrect clock or instrument panel")
    t = WARM + 7 * w
    result = np.zeros((2, N))
    lost = np.zeros((2, N), dtype=bool)
    for j, key in enumerate(("base", "stress")):
        terms = Cases[key]
        for k, row in enumerate(target):
            cash = BUDGET
            for i in np.flatnonzero(row):
                if row[i] not in (0.25, 0.5):
                    raise ValueError("Unregistered share")
                amount = BUDGET / (2 if row[i] == 0.5 else 4)
                fill = trade(
                    float(p.x[t, i, 1 + j]), amount, float(p.x[t - 1, i, Q]), terms
                )
                if fill is None:
                    continue
                cash -= fill.cost
                px, credit = dispose(float(p.x[t + 6, i, j]), fill.qty, terms)
                if px * fill.qty >= 10:
                    cash += credit
                else:
                    lost[j, k] = True
            if cash < 0:
                raise ArithmeticError("Unfunded simulated order")
            result[j, k] = float((cash - BUDGET) / BUDGET)
    return result, lost


@dataclass(frozen=True)
class Record:
    stamp: int
    x: np.ndarray
    pnl: np.ndarray
    lost: np.ndarray = field(default_factory=lambda: np.zeros((2, N), dtype=bool))

    def __post_init__(self):
        if (
            self.x.shape != (FEATURES,)
            or self.pnl.shape != (2, N)
            or self.lost.shape != (2, N)
            or self.lost.dtype != bool
            or not np.isfinite(self.pnl).all()
            or np.any(self.pnl < -1)
            or np.isinf(self.x).any()
        ):
            raise ValueError("Invalid weekly outcome")
        self.x.flags.writeable = False
        self.pnl.flags.writeable = False
        self.lost.flags.writeable = False


def ranks(ret: np.ndarray, lost: np.ndarray | None = None) -> np.ndarray:
    if (
        ret.ndim != 3
        or ret.shape[1:] != (2, N)
        or len(ret) < NEIGHBORS
        or not np.isfinite(ret).all()
        or np.any(ret < -1)
    ):
        raise ValueError("Insufficient or invalid analog outcomes")
    if lost is not None and (lost.dtype != bool or lost.shape != ret.shape):
        raise ValueError("Invalid liquidation status")
    worst = ret.min(axis=1)
    settled = np.ones_like(worst, dtype=bool) if lost is None else ~lost.any(axis=1)
    bounded = np.minimum(worst, 0.25)
    margin = float(GOAL)
    return (
        bounded
        + 0.35 * np.minimum(worst, 0)
        + 0.04 * ((worst >= margin) & settled)
        - 0.02 * (worst <= -margin)
    ).mean(axis=0)


def choose(
    history: list[Record], stamp: int, x: np.ndarray, available: np.ndarray, mode: str
) -> tuple[np.ndarray, dict]:
    _check(available)
    if mode not in MODES or x.shape != (FEATURES,):
        raise ValueError("Unknown observation or method")
    recent = history[-MEMORY:]
    if any(
        row.stamp != stamp - (len(recent) - k) * WEEK for k, row in enumerate(recent)
    ):
        raise ValueError("Need consecutive completed weeks immediately before decision")
    empty = np.zeros(available.shape[1])
    decision = {"chosen": [], "neighbors": [], "scores": []}
    if len(recent) < NEIGHBORS:
        return empty, decision
    if mode == "majors":
        return available[0].copy(), {**decision, "chosen": [0]}
    dims = {"index": FEATURES, "late": FEATURES, "price": 5, "unconditional": 0}[mode]
    if not np.isfinite(x[:dims]).all():
        return empty, decision
    candidates = [q for q in reversed(recent) if np.isfinite(q.x[:dims]).all()]
    if len(candidates) < NEIGHBORS:
        return empty, decision
    if dims:
        candidates.sort(key=lambda q: float(np.sum((q.x[:dims] - x[:dims]) ** 2)))
        candidates = candidates[:NEIGHBORS]
    scores = ranks(
        np.stack([z.pnl for z in candidates]), np.stack([z.lost for z in candidates])
    )
    winners = [int(k) for k in np.argsort(-scores, kind="stable")[:2] if scores[k] > 0]
    for k in winners:
        empty += 0.5 * available[k]
    return empty, {
        "chosen": winners,
        "neighbors": [q.stamp for q in candidates],
        "scores": scores.tolist(),
    }

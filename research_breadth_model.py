"""Cross-sectional forecasts from at most 52 settled weeks, with one vote per calendar week."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from research_breadth_data import BAR, HISTORY, WEEK, Frame
from research_breadth_features import CELLS, FEATURES, INDEX, Context
from research_relay_grid import TARGET, revenue

HORIZONS = (3, 6, 12, 24)
SCHEDULES = tuple((h, i, tuple(range(i, WEEK - h, h + 1))) for h in HORIZONS for i in range(4))
TICKS = {h: sorted({t for span, _, ticks in SCHEDULES if span == h for t in ticks}) for h in HORIZONS}
METHODS = ("repair", "lead", "relief", "ridge", "analogs", "combined", "tail", "agreement")
FILTERS = ("all", "mean", "both", "balanced", "selective")
SIZES = (1, 2, 4)
CAPACITY = max(SIZES)
LENGTH = 52
DIM = len(FEATURES)


@dataclass(frozen=True)
class Outcomes:
    base: np.ndarray
    stress: np.ndarray
    active: np.ndarray


def returns(p: Frame, w: int, h: int) -> Outcomes:
    """One position in isolation. Next two hourly opens are allowed for a missing liquidation."""
    if h not in HORIZONS or not 0 <= w < p.weeks:
        raise ValueError("Invalid clock")
    tick = HISTORY + w * WEEK
    op = p.x[tick : tick + WEEK, :, :5]
    factors = np.ones((2, WEEK, len(p.names)))
    for i, (lag, fee, impact) in enumerate(((0, 0.002, 0.0015), (2, 0.004, 0.003))):
        entry = op[:-h, :, lag]
        after = op[h:, :, lag : lag + 3]
        sale = np.where(
            np.isfinite(after[:, :, 0]),
            after[:, :, 0],
            np.where(np.isfinite(after[:, :, 1]), after[:, :, 1], np.nan_to_num(after[:, :, 2])),
        )
        factors[i, :-h] = np.where(np.isfinite(entry), revenue(sale / entry, fee, impact), 1.0)
    return Outcomes(factors[0], factors[1], np.isfinite(op[:, :, 0]) & (np.arange(WEEK)[:, None] < WEEK - h))


@dataclass(frozen=True)
class Stats:
    xx: np.ndarray
    xy: np.ndarray
    mean: np.ndarray
    buckets: np.ndarray
    present: np.ndarray
    samples: int


def raw_stats(ctx: Context, ret: Outcomes, h: int) -> Stats:
    valid = ctx.valid.copy()
    valid[~np.isin(np.arange(WEEK), TICKS[h])] = False
    a = ctx.x[valid]
    n = len(a)
    both = np.minimum(ret.base[valid], ret.stress[valid])
    payout = 0.5 * (ret.base[valid] + ret.stress[valid]) - 1.0
    y = np.column_stack((np.minimum(0.25, payout), both >= TARGET, both <= 0.95))
    groups = ctx.cell[valid]
    count = np.bincount(groups, minlength=CELLS)
    values = np.stack([np.bincount(groups, y[:, i], minlength=CELLS) for i in range(3)], axis=1)
    return Stats(
        a.T @ a / max(n, 1),
        a.T @ y / max(n, 1),
        y.sum(axis=0) / max(n, 1),
        values / np.maximum(count[:, None], 1),
        count > 0,
        n,
    )


@dataclass(frozen=True)
class Forecast:
    ridge: np.ndarray
    cells: np.ndarray
    weeks: int


def fit(history: list[Stats]) -> Forecast:
    rows = [row for row in history[-LENGTH:] if row.samples]
    n = len(rows)
    if not n:
        return Forecast(np.zeros((DIM, 3)), np.zeros((CELLS, 3)), 0)
    penalty = np.eye(DIM) * (0.04 * n)
    penalty[0, 0] = 0
    gram = np.sum([r.xx for r in rows], axis=0) + penalty
    xy = np.sum([r.xy for r in rows], axis=0)
    weights = np.linalg.solve(gram, xy)
    prior = np.mean([r.mean for r in rows], axis=0)
    count = np.sum([r.present for r in rows], axis=0)
    local = np.sum([r.buckets for r in rows], axis=0)
    shrunk = (local + 6 * prior) / (count[:, None] + 6)
    return Forecast(weights, shrunk, n)


class Rolling:
    def __init__(self):
        self.until: int | None = None
        self.rows: dict[int, deque[Stats]] = {h: deque(maxlen=LENGTH) for h in HORIZONS}

    def _check(self, start: int):
        if self.until is not None and start != self.until:
            raise ValueError("Missing or repeated week")

    def before(self, start: int) -> dict[int, Forecast]:
        self._check(start)
        return {h: fit(list(items)) for h, items in self.rows.items()}

    def observe(self, start: int, rows: dict[int, Stats]):
        self._check(start)
        if set(rows) != set(HORIZONS):
            raise ValueError("Incomplete target set")
        for h, row in rows.items():
            self.rows[h].append(row)
        self.until = start + WEEK * BAR


def forecasts(f: Forecast, c: Context) -> tuple[np.ndarray, np.ndarray]:
    """Second and third columns are estimated frequencies, with no calibration guarantee."""
    a = c.x @ f.ridge
    a[:, :, 0] = np.clip(a[:, :, 0], -1, 0.25)
    a[:, :, 1:] = np.clip(a[:, :, 1:], 0, 1)
    return a, f.cells[c.cell]


def rankings(c: Context, f: Forecast, allowed: np.ndarray) -> np.ndarray:
    """One-based IDs. Never fill unused seats with the next failing instrument."""
    if allowed.shape != (c.valid.shape[1],) or allowed.dtype != bool:
        raise ValueError("Invalid universe")
    valid = c.valid & allowed[None]
    ridge, local = forecasts(f, c)
    mu, up, down = (0.5 * (ridge[:, :, i] + local[:, :, i]) for i in range(3))
    r, prior = ridge[:, :, 0], local[:, :, 0]
    consensus = np.minimum(r, prior)
    trained = f.weeks >= 12
    filters = np.stack(
        (
            valid,
            valid & trained & (mu > 0),
            valid & trained & (consensus > 0),
            valid & trained & (mu > 0) & (up > down),
            valid & trained & (consensus > 0) & (up > down) & (mu > 0.005),
        ),
        axis=1,
    )

    def x(key):
        return c.x[:, :, INDEX[key]]

    repair = x("peer_gap") * (0.5 + x("commonality")) + 0.8 * x("fresh_flow") + 0.35 * x("close_location")
    lead = -x("peer_gap") + 0.6 * x("flow") + 0.35 * x("turnover") + 0.25 * x("momentum")
    relief = x("market_gap") + 0.6 * x("relative_buy") + 0.3 * x("last_move") - 0.2 * x("volatility")
    scores = (repair, lead, relief, r, prior, mu, mu + 0.06 * (up - down), consensus + 0.002 * repair)
    result = np.zeros((WEEK, len(METHODS), len(FILTERS), CAPACITY), dtype=np.uint16)
    for i, score in enumerate(scores):
        if not trained and i >= 3:
            continue
        take = np.where(filters, score[:, None], -np.inf)
        if not valid.any():
            break
        for j in range(CAPACITY):
            at = take.argmax(axis=2)
            v = np.take_along_axis(take, at[:, :, None], axis=2)[:, :, 0]
            result[:, i, :, j] = np.where(np.isfinite(v), at + 1, 0)
            np.put_along_axis(take, at[:, :, None], -np.inf, axis=2)
    return result

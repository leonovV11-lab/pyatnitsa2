"""Rolling two-block regression with a separate, purged error calibration.

Each time slice has unit weight, regardless of the number of assets. Weights
and calibration are frozen for the following six hours. The top-decile error
is measured only on the held-back calibration window, never on the test order.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from research_launch_adaptive_features import LIFE, STEP, View
from research_launch_adaptive_label import Observation
from research_launch_day_source import DAY

TRAIN = 24 * DAY + LIFE
REFIT = DAY // 4
RIDGE = 0.05
COLUMNS = ("reserved_net", "change", "up", "fill", "profitable_if_filled")
PROJECTIONS = (
    "old",
    "recent",
    "expected",
    "up",
    "low",
    "median",
    "high",
    "p_fill",
    "p_win",
)


def split(now: int):
    if now % STEP:
        raise ValueError("misaligned training calendar")
    old = range(now - TRAIN, now - 14 * DAY - LIFE, STEP)
    recent = range(now - 14 * DAY, now - 4 * DAY, STEP)
    calibration = range(now - 3 * DAY - LIFE, now - LIFE, STEP)
    return old, recent, calibration


@dataclass(frozen=True)
class Dataset:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Model:
    tick: int
    weights: np.ndarray
    adjust: np.ndarray
    residual: np.ndarray
    counts: np.ndarray


def block(seq: range, observed: Mapping[int, Observation]):
    times = []
    features = []
    labels = []
    for t in seq:
        z = observed.get(t)
        if z is None or z.q.tick != t:
            raise ValueError("incomplete or shifted history")
        ok = np.isfinite(z.net) & np.isfinite(z.change) & np.isfinite(z.fill)
        if not ok.any():
            continue
        n = z.net[ok]
        change = z.change[ok]
        y = np.column_stack(
            [np.clip(n, -0.1, 0.1), change, change > 0, z.fill[ok], n > 0]
        )
        labels.append(y)
        times.append(np.full(len(y), t, dtype=np.int64))
        features.append(z.q.x[ok])
    if not times:
        return None
    return Dataset(np.concatenate(times), np.vstack(features), np.vstack(labels))


def weights(t: np.ndarray):
    if t.ndim != 1 or not len(t) or (np.diff(t) < 0).any():
        raise ValueError("wrong order")
    counts = np.diff(np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)])
    return np.repeat(1.0 / (len(counts) * counts), counts)


def regress(x: np.ndarray, y: np.ndarray, t: np.ndarray):
    if (
        x.ndim != 2
        or len(t) != len(x)
        or len(y) != len(x)
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("invalid regression sample")
    w = weights(t)
    mx = w @ x
    my = w @ y
    design = x - mx
    z = design.T * w
    gram = z @ design
    gram.flat[:: len(gram) + 1] += RIDGE
    slope = np.linalg.solve(gram, z @ (y - my))
    return np.concatenate((np.asarray(my - mx @ slope)[None], slope))


def fit_block(d: Dataset):
    eligible = d.y[:, 3] == 1
    targets = d.y[:, :4].copy()
    targets[:, 1] = np.clip(targets[:, 1], -0.10, 0.10)
    coeff = regress(d.x, targets, d.t)
    win = regress(d.x[eligible], d.y[eligible, 4], d.t[eligible])
    return np.column_stack((coeff, win))


def predict(x: np.ndarray, coeff: np.ndarray):
    return coeff[0] + x @ coeff[1:]


def calibrate(d: Dataset, coef: np.ndarray):
    f = predict(d.x, coef)
    ed = d.y - f
    w = weights(d.t)
    shift = w @ ed
    valid = d.y[:, 3] == 1
    shift[4] = weights(d.t[valid]) @ ed[valid, 4]
    # For cash forecasts estimate the optimism of picking leaders.
    edge = np.r_[0, np.flatnonzero(np.diff(d.t)) + 1, len(d.t)]
    deviations = []
    for a, b in pairwise(edge):
        top = np.argsort(-f[a:b, 0], kind="stable")[: (b - a + 9) // 10]
        deviations.append(float(ed[a:b, 0][top].mean()))
    shift[0] = np.mean(deviations)
    # Inverse empirical CDF with equal total weight per timestamp.
    k = np.argsort(ed[:, 1], kind="stable")
    p = np.cumsum(w[k])
    p[-1] = 1.0
    q = ed[k[np.searchsorted(p, [0.10, 0.50, 0.90])], 1]
    return shift, q


def fit(now: int, observed: Mapping[int, Observation]):
    samples = []
    counts = []
    for seq in split(now):
        d = block(seq, observed)
        if d is None or not (d.y[:, 3] == 1).any():
            return None
        samples.append(d)
        counts.append((len(d.t), len(np.unique(d.t)), int(d.y[:, 3].sum())))
    old, recent, held = samples
    coef = np.stack([fit_block(old), fit_block(recent)])
    correction, q = calibrate(held, coef.mean(0))
    return Model(now, coef, correction, q, np.array(counts, dtype=np.int64))


def ranked(scores: np.ndarray, allowed: np.ndarray):
    order = np.argsort(-scores, kind="stable")
    take = order[allowed[order]]
    r = np.zeros(len(scores), dtype=np.int16)
    r[take] = np.arange(1, len(take) + 1)
    return r


def forecast(q: View, model: Model | None):
    n = len(q.ids)
    if model is None:
        return {
            **{k: np.full(n, np.nan) for k in PROJECTIONS},
            "rank": np.zeros(n, dtype=np.int16),
            "all_rank": np.zeros(n, dtype=np.int16),
        }
    if not model.tick <= q.tick < model.tick + REFIT:
        raise ValueError("expired or future model")
    old = predict(q.x, model.weights[0])
    recent = predict(q.x, model.weights[1])
    means = (old + recent) * 0.5
    estimate = means + model.adjust
    expected = estimate[:, 0]
    up, fill, win = np.clip(estimate[:, 2:].T, 0.0, 1.0)
    quant = np.maximum(-1.0, means[:, 1, None] + model.residual)
    good = (old[:, 0] > 0) & (recent[:, 0] > 0) & (expected > 0) & (fill >= 0.40)
    return {
        "old": old[:, 0],
        "recent": recent[:, 0],
        "expected": expected,
        "up": up,
        "low": quant[:, 0],
        "median": quant[:, 1],
        "high": quant[:, 2],
        "p_fill": fill,
        "p_win": win,
        "rank": ranked(expected, good),
        "all_rank": ranked(expected, np.ones(n, bool)),
    }

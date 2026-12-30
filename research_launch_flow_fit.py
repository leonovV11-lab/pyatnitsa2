"""Conditional net profit, execution and rolling calibration, OKX history only."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from research_launch_adaptive_features import LIFE, STEP, View
from research_launch_adaptive_fit import REFIT, predict, ranked, regress, split, weights
from research_launch_adaptive_label import Observation
from research_launch_flow_tape import augment

OUTPUTS = ("net_if_executed", "change", "up", "fill", "win_if_executed")
PROJECTIONS = (
    "old",
    "recent",
    "conditional",
    "expected",
    "floor",
    "score",
    "up",
    "low",
    "median",
    "high",
    "p_fill",
    "p_win",
    "prior_up",
    "prior_fill",
    "prior_win",
)


@dataclass(frozen=True)
class Layer:
    obs: Observation
    flow: np.ndarray


@dataclass(frozen=True)
class Sample:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Model:
    tick: int
    weights: np.ndarray
    shift: np.ndarray
    residual: np.ndarray
    counts: np.ndarray
    prior: np.ndarray


def collect(seq: range, obs: Mapping[int, Layer], signed: bool):
    t = []
    xs = []
    ys = []
    for k in seq:
        row = obs.get(k)
        if row is None or row.obs.q.tick != k:
            raise ValueError("missing mature observation")
        z = row.obs
        ok = np.isfinite(z.net) & np.isfinite(z.fill) & np.isfinite(z.change)
        if not ok.any() or (signed and not np.isfinite(row.flow).all()):
            continue
        price = z.change[ok]
        n = z.net[ok]
        fill = z.fill[ok]
        if not np.isin(fill, (0.0, 1.0)).all() or np.any((fill == 0) & (n != 0)):
            raise ValueError("inconsistent execution label")
        x = z.q.x[ok]
        xs.append(augment(x, row.flow) if signed else x)
        ys.append(np.column_stack((n, price, price > 0, fill, n > 0)))
        t.append(np.full(len(n), k, np.int64))
    if not t:
        return None
    return Sample(np.concatenate(t), np.vstack(xs), np.vstack(ys))


def coefficients(d: Sample):
    """Unknown outcomes are removed earlier. No-fill is not a cash loss."""
    eligible = d.y[:, 3] == 1
    targets = d.y[:, 1:4].copy()
    targets[:, 0] = np.clip(targets[:, 0], -0.10, 0.10)
    all_rows = regress(d.x, targets, d.t)
    paid = regress(d.x[eligible], d.y[eligible][:, [0, 4]], d.t[eligible])
    return np.column_stack([paid[:, 0], all_rows, paid[:, 1]])


def prior(d: Sample):
    ok = d.y[:, 3] == 1
    return np.r_[weights(d.t) @ d.y[:, 2:4], weights(d.t[ok]) @ d.y[ok, 4]]


def adjustments(d: Sample, coef: np.ndarray):
    forecast = predict(d.x, coef)
    err = d.y - forecast
    w = weights(d.t)
    shift = w @ err
    paid = d.y[:, 3] == 1
    if not paid.any():
        return None
    shift[4] = weights(d.t[paid]) @ err[paid, 4]
    # Form the leaders before revealing who actually traded. Do not treat
    # unpurchased forecasts as a validation sample of profitable trades.
    edges = np.r_[0, np.flatnonzero(np.diff(d.t)) + 1, len(d.t)]
    by_slice = []
    for a, b in pairwise(edges):
        take = a + np.argsort(-forecast[a:b, 0], kind="stable")[: (b - a + 9) // 10]
        chosen = take[paid[take]]
        if len(chosen):
            by_slice.append(float(err[chosen, 0].mean()))
    if not by_slice:
        return None
    shift[0] = np.mean(by_slice)
    order = np.argsort(err[:, 1], kind="stable")
    cdf = w[order].cumsum()
    cdf[-1] = 1.0
    residual = err[order[np.searchsorted(cdf, [0.10, 0.50, 0.90])], 1]
    return shift, residual


def fit(now: int, obs: Mapping[int, Layer], signed: bool):
    blocks = []
    counts = []
    for seq in split(now):
        if seq[-1] + LIFE >= now or seq.step != STEP:
            raise ValueError("labels not available")
        group = collect(seq, obs, signed)
        if group is None or not (group.y[:, 3] == 1).any():
            return None
        blocks.append(group)
        counts.append([len(group.t), len(np.unique(group.t)), int(group.y[:, 3].sum())])
    old, new, held = blocks
    w = np.stack([coefficients(old), coefficients(new)])
    correction = adjustments(held, w.mean(0))
    if correction is None:
        return None
    shift, residual = correction
    return Model(
        now,
        w,
        shift,
        residual,
        np.asarray(counts, dtype=np.int64),
        0.5 * (prior(old) + prior(new)),
    )


def estimate(q: View, model: Model | None, flow: np.ndarray | None):
    n = len(q.ids)
    if model is None or (flow is not None and not np.isfinite(flow).all()):
        return {
            **{k: np.full(n, np.nan) for k in PROJECTIONS},
            "rank": np.zeros(n, np.int16),
            "all_rank": np.zeros(n, np.int16),
        }
    if not model.tick <= q.tick < model.tick + REFIT:
        raise ValueError("expired or premature forecast")
    x = q.x if flow is None else augment(q.x, flow)
    if model.weights.shape != (2, x.shape[1] + 1, len(OUTPUTS)):
        raise ValueError("wrong factor space")
    old = predict(x, model.weights[0])
    recent = predict(x, model.weights[1])
    mid = (old + recent) * 0.5
    calibrated = mid + model.shift
    move, fill, win = np.clip(calibrated[:, 2:].T, 0, 1)
    conditional = calibrated[:, 0]
    lower = np.minimum(old[:, 0], recent[:, 0]) + model.shift[0]
    score = lower * fill * np.minimum(q.limit, 100.0)
    interval = np.maximum(-1.0, mid[:, 1, None] + model.residual)
    if (
        not np.isfinite(calibrated).all()
        or not np.isfinite(score).all()
        or not np.isfinite(interval).all()
    ):
        raise ValueError("non-finite prediction")
    return {
        "old": old[:, 0],
        "recent": recent[:, 0],
        "conditional": conditional,
        "expected": conditional * fill,
        "floor": lower,
        "score": score,
        "up": move,
        "low": interval[:, 0],
        "median": interval[:, 1],
        "high": interval[:, 2],
        "p_fill": fill,
        "p_win": win,
        "prior_up": np.full(n, model.prior[0]),
        "prior_fill": np.full(n, model.prior[1]),
        "prior_win": np.full(n, model.prior[2]),
        "rank": ranked(score, score > 0),
        "all_rank": ranked(score, np.ones(n, bool)),
    }

"""Frozen, lagged first-passage classification and realizable payout calibration.

Only split() can choose training and validation rows. A 12-hour gap separates
their labels. A second full 12 hours separates the last cutoff from the
current scoring day. Probability calibration applies after selection.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import numpy as np

from research_launch_adaptive_features import LIFE, STEP
from research_launch_adaptive_fit import TRAIN, ranked, weights
from research_launch_day_source import DAY
from research_launch_model import SETTINGS
from research_launch_okx_source import sha

COLUMNS = (
    "p_fill",
    "p_hit",
    "p_win",
    "conditional",
    "expected",
    "score",
    "raw_fill",
    "raw_hit",
    "prior_fill",
    "prior_hit",
    "prior_win",
)
FIELDS = ("fill_shift", "hit_shift", "net_hit", "net_miss", "win_hit", "win_miss")


@dataclass(frozen=True)
class Model:
    tick: int
    fill: object
    hit: object
    cal: np.ndarray
    prior: np.ndarray
    counts: dict


def split(t: int):
    if t % STEP:
        raise ValueError("incorrect model clock")
    return (t - TRAIN, t - 5 * DAY), (t - 4 * DAY - LIFE, t - LIFE)


def learn(x: np.ndarray, y: np.ndarray, t: np.ndarray):
    if not len(y) or not np.isin(y, (0, 1)).all():
        raise ValueError("bad classifier target")
    if np.all(y == y[0]):
        return float(y[0])
    gbm = importlib.import_module("lightgbm")
    if gbm.__version__ != "4.6.0":
        raise RuntimeError("requires LightGBM 4.6.0")
    params = {**SETTINGS, "objective": "binary"}
    w = weights(t)
    data = gbm.Dataset(
        np.ascontiguousarray(x),
        label=y.astype(float),
        weight=w / w.mean(),
        params=params,
    )
    return gbm.train(params, data, num_boost_round=60)


def predict(model, x: np.ndarray):
    if isinstance(model, float):
        return np.full(len(x), model)
    return np.asarray(model.predict(x, num_threads=2))


def fingerprint(model):
    # Keep identities for exact local re-fits, never deserialize a model file.
    return sha(
        (str(model) if isinstance(model, float) else model.model_to_string()).encode()
    )


def reference(t: np.ndarray, fill: np.ndarray, event: np.ndarray, net: np.ndarray):
    m = fill == 1
    wf = weights(t[m])
    return np.array([weights(t) @ fill, wf @ (event[m] == 1), wf @ (net[m] > 0)])


def permitted(x: np.ndarray):
    # Only the optional lagged rates may be individually unknown.
    if x.ndim != 2 or x.shape[1] not in (13, 21, 24) or np.isinf(x).any():
        raise ValueError("invalid model features")
    return np.isfinite(x[:, :21]).all(1)


def portion(z: dict, lower: int, upper: int):
    i, j = np.searchsorted(z["tick"], [lower, upper])
    data = {k: z[k][i:j] for k in ("tick", "x", "fill", "event", "net")}
    ok = permitted(data["x"]) & np.isfinite(data["net"]) & np.isfinite(data["fill"])
    paid = data["fill"] == 1.0
    if (
        np.any(ok & (paid != np.isfinite(data["event"])))
        or np.any(ok & ~paid & (data["net"] != 0))
        or not np.isin(data["fill"][ok], (0.0, 1.0)).all()
        or not np.isin(data["event"][ok & paid], (-1.0, 0.0, 1.0)).all()
    ):
        raise ValueError("inconsistent event state")
    return {k: v[ok] for k, v in data.items()}


def calibration(z: dict, pfill: np.ndarray, phit: np.ndarray):
    t = z["tick"]
    if not len(t):
        return None
    shift = weights(t) @ (z["fill"] - pfill)
    _, first, n = np.unique(t, return_index=True, return_counts=True)
    best = np.concatenate(
        [
            a + np.argsort(-phit[a : a + b], kind="stable")[: (b + 9) // 10]
            for a, b in zip(first, n, strict=True)
        ]
    )
    # Filtering by execution happens after the full cross-sectional ranking.
    paid = best[z["fill"][best] == 1]
    yes = z["event"][paid] == 1
    hits = paid[yes]
    misses = paid[~yes]
    if not len(hits) or not len(misses):
        return None
    correction = weights(t[paid]) @ (yes - phit[paid])

    def avg(ix):
        net = z["net"][ix]
        w = weights(t[ix])
        return w @ net, w @ (net > 0)

    g1, p1 = avg(hits)
    g0, p0 = avg(misses)
    return np.array([shift, correction, g1, g0, p1, p0]), {
        "cal_top": len(best),
        "cal_bought": len(paid),
        "cal_hit": len(hits),
    }


def fit(z: dict, t: int):
    training, validation = split(t)
    a = portion(z, *training)
    b = portion(z, *validation)
    paid = a["fill"] == 1
    if not paid.any() or not len(b["tick"]):
        return None
    target = a["event"][paid] == 1
    purchase = learn(a["x"], a["fill"], a["tick"])
    success = learn(a["x"][paid], target, a["tick"][paid])
    calibration_result = calibration(
        b, predict(purchase, b["x"]), predict(success, b["x"])
    )
    if not calibration_result:
        return None
    values, counts = calibration_result
    stats = {
        "training": len(paid),
        "filled": int(paid.sum()),
        "target": int(target.sum()),
        "held": len(b["tick"]),
        **counts,
    }
    prior = reference(a["tick"], a["fill"], a["event"], a["net"])
    return Model(t, purchase, success, values, prior, stats)


def assess(model: Model | None, x: np.ndarray, cap: np.ndarray, when: int):
    n = len(x)
    output = {k: np.full(n, np.nan) for k in COLUMNS}
    ok = permitted(x)
    if cap.shape != (n,) or not np.isfinite(cap).all() or np.any(cap <= 0):
        raise ValueError("wrong cash ceiling")
    if model is not None and not model.tick <= when < model.tick + DAY:
        raise ValueError("unavailable prediction")
    if model is not None and ok.any():
        fill_shift, hit_shift, n1, n0, p1, p0 = model.cal
        observed = predict(model.fill, x[ok])
        first = predict(model.hit, x[ok])
        f = np.clip(observed + fill_shift, 0.0, 1.0)
        p = np.clip(first + hit_shift, 0.0, 1.0)
        conditional = p * n1 + (1.0 - p) * n0
        expected = conditional * f
        cash = expected * np.minimum(cap[ok], 100.0)
        win = np.clip(p * p1 + (1.0 - p) * p0, 0.0, 1.0)
        for key, val in zip(
            COLUMNS,
            (f, p, win, conditional, expected, cash, observed, first, *model.prior),
            strict=True,
        ):
            if not np.isfinite(val).all():
                raise ValueError("bad estimate")
            output[key][ok] = val
    score = output["score"]
    output["rank"] = ranked(score, score > 0)
    output["all_rank"] = ranked(score, np.isfinite(score))
    return output

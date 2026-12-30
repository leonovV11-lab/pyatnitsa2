"""Day-balanced, strictly prior calibration for the six fixed V24 groups.

Every signal keeps its observed rank. When the top group has no measurable
advantage, the filtered arm abstains instead of promoting a lower rank.
"""

from __future__ import annotations

import numpy as np

from research_launch_adaptive_features import LIFE, STEP
from research_launch_adaptive_fit import TRAIN
from research_launch_adaptive_verify import require
from research_launch_day_source import DAY

N_GROUPS = 6
LEADERS = 3
VALUES = (
    "p_win",
    "p_hit",
    "p_fill",
    "p_up",
    "expected",
    "conditional",
    "low",
    "median",
    "high",
)
LEARNING = ("tick", "group", "fill", "net", "event", "change")
PREDICTORS = ("tick", "group", "local_rank", "regime")


def intervals(d):
    start = d - TRAIN
    return tuple((start + i * 6 * DAY, start + (i + 1) * 6 * DAY) for i in range(4))


def clock_weights(t: np.ndarray, midnight: int):
    if t.ndim != 1 or not len(t) or (np.diff(t) < 0).any() or np.any(t % STEP):
        raise ValueError("unusable decision clock")
    cuts, freq = np.unique(t, return_counts=True)
    _, c = np.unique((cuts - midnight) // DAY, return_counts=True)
    w = 1.0 / (len(c) * np.repeat(c, c) * freq)
    return np.repeat(w, freq)


def describe(s: dict, d: int):
    n = len(s["tick"])
    fill = s["fill"]
    net = s["net"]
    event = s["event"]
    change = s["change"]
    if not n:
        return {"rows": 0, "filled": 0, **{k: np.nan for k in VALUES}}
    paid = fill == 1
    if (
        not np.isin(fill, [0.0, 1.0]).all()
        or not np.isfinite(net).all()
        or not np.isfinite(change).all()
        or np.any(net[~paid] != 0.0)
        or not np.isin(event[paid], [-1.0, 0.0, 1.0]).all()
        or not np.isnan(event[~paid]).all()
    ):
        raise ValueError("incomplete observations")
    w = clock_weights(s["tick"], d)
    f = float(w[paid].sum())

    def given(values):
        return float(np.sum(w[paid] * values[paid]) / f) if f else np.nan

    order = np.argsort(change, kind="stable")
    acc = np.cumsum(w[order])
    require(abs(acc[-1] - 1.0) < 1e-9, "bad scenario weights")
    pos = np.searchsorted(acc, np.array([0.1, 0.5, 0.9]) - 1e-12)
    quantiles = change[order[pos]]
    return {
        "rows": n,
        "filled": int(paid.sum()),
        "p_up": float(np.sum(w * (change > 0))),
        "p_fill": min(1.0, f),
        "p_hit": given(event == 1),
        "p_win": given(net > 0),
        "conditional": given(net),
        "expected": float(np.sum(w * net)),
        "low": float(quantiles[0]),
        "median": float(quantiles[1]),
        "high": float(quantiles[2]),
    }


def estimate(history: dict, d: int):
    ticks = history["tick"]
    blocks = intervals(d)
    if np.any(np.diff(ticks) < 0) or blocks[-1][1] != d - LIFE:
        raise ValueError("incorrect example order")
    lower, upper = np.searchsorted(ticks, [blocks[0][0], blocks[-1][1]])
    data = {k: history[k][lower:upper] for k in LEARNING}
    valid = np.isfinite(data["net"])
    t = data["tick"]
    group = data["group"]
    if np.any((group < 0) | (group >= N_GROUPS)) or (len(t) and t[-1] + LIFE >= d):
        raise ValueError("unknown group or unavailable label")

    def summarize(mask):
        return describe({k: v[mask] for k, v in data.items()}, d)

    rows = [summarize(valid & (group == i)) for i in range(N_GROUPS)]
    parts = [
        summarize(valid & (group == LEADERS) & (t >= u) & (t < v)) for u, v in blocks
    ]
    count = np.array([a["rows"] for a in parts], dtype=np.int64)
    predicted = np.array([a["expected"] for a in parts], float)
    allowed = bool(
        np.all(count > 0)
        and np.count_nonzero(predicted > 0) >= 3
        and rows[LEADERS]["expected"] > 0
    )
    return {
        "tick": int(d),
        "allowed": int(allowed),
        "block_rows": count,
        "block_expected": predicted,
        **{k: np.array([r[k] for r in rows]) for k in ("rows", "filled", *VALUES)},
    }


def forecast(current: dict, model: dict):
    t = current["tick"]
    d = model["tick"]
    group = current["group"]
    local = current["local_rank"]
    regime = current["regime"]
    if (
        np.any((t < d) | (t >= d + DAY))
        or np.any((group < 0) | (group >= N_GROUPS))
        or not np.array_equal(group // 3, regime)
        or not np.array_equal(local > 0, group % 3 == 0)
        or not np.isin(local, (0, 1, 2)).all()
        or model["allowed"] not in (0, 1)
    ):
        raise ValueError("misaligned daily predictions")
    raw = local * regime
    return {
        "refit": np.full(len(t), d, dtype=np.int64),
        "allowed": np.full(len(t), model["allowed"], dtype=np.int8),
        "rank": raw * model["allowed"],
        "raw_rank": raw,
        **{k: model[k][group] for k in VALUES},
    }


def rolling(z: dict, start: int, stop: int):
    t = z["tick"]
    i = z["asset"]
    if (
        not len(t)
        or stop <= start
        or (stop - start) % DAY
        or np.any(t % STEP)
        or np.any(t < start - TRAIN)
        or np.any(t >= stop)
        or np.any((i < 0) | (i >= 10000))
        or np.any(np.diff(t.astype(np.int64) * 10000 + i) <= 0)
    ):
        raise ValueError("invalid decision sequence")
    rows = []
    models = []
    for d in range(start, stop, DAY):
        a, b, c, e = np.searchsorted(t, [d - TRAIN, d - LIFE, d, d + DAY])
        # Both prediction and training receive explicit allowlists and time slices.
        model = estimate({k: z[k][a:b] for k in LEARNING}, d)
        rows.append(forecast({k: z[k][c:e] for k in PREDICTORS}, model))
        models.append(model)
    offsets = int(np.searchsorted(t, start))
    preds = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    dates = {k: np.stack([m[k] for m in models]) for k in models[0]}
    require(
        np.array_equal(preds["refit"], start + ((t[offsets:] - start) // DAY) * DAY),
        "missing daily estimates",
    )
    return preds, dates

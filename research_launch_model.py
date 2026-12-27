"""Walk forward once per week. Separate history for fitting and forecast errors.

Evaluation code reads only public history. The optional LightGBM package is
loaded only when the offline fit is requested, never while importing the bot.
python research_launch_model.py PANEL OUTPUT --first 0 --stop 52
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
from pathlib import Path
from typing import Any

import numpy as np

from research_launch_features import BASE, FLOW
from research_launch_panel import (
    COLUMNS,
    load_week,
    monday,
    read_npz,
    safe_npz,
    weekfile,
)

ARMS = ("full", "base", "flow", "swap")
HEADS = ("early", "positive", "absolute", "relative")
SETTINGS = {
    "learning_rate": 0.05,
    "max_depth": 4,
    "num_leaves": 10,
    "max_bin": 63,
    "min_data_in_leaf": 300,
    "lambda_l2": 10,
    "verbosity": -1,
    "num_threads": 2,
    "force_col_wise": True,
    "deterministic": True,
    "seed": 617,
    "metric": "None",
    "feature_pre_filter": False,
}


def training(w: int) -> range:
    if not -5 <= w < 103:
        raise ValueError("insufficient history or week outside the protocol")
    return range(max(-16, w - 27), w - 1)


def validation(w: int) -> range:
    if not 0 <= w < 103:
        raise ValueError("no prior out-of-sample corrections for this week")
    return range(w - 5, w - 1)


def groups(ticks):
    if len(ticks):
        breaks = np.flatnonzero(ticks[:-1] != ticks[1:]) + 1
        if np.any(ticks[breaks] < ticks[breaks - 1]):
            raise ValueError("observations out of order")
        for a, b in zip(np.r_[0, breaks], np.r_[breaks, len(ticks)], strict=True):
            yield slice(int(a), int(b))


def inputs(panel):
    sel = panel["eligible"]
    return {k: panel[k][sel] for k in ("tick", "asset", "turnover", "features")}


def labeled(panel):
    return {
        **inputs(panel),
        **{k: panel[k][panel["eligible"]] for k in ("net", "early", "change24")},
    }


def examples(history):
    xx, yy, ww = [], [], []
    for week in history:
        net = week["net"]
        clipped = np.clip(net, -0.10, 0.15)
        relative = clipped.copy()
        weight = np.zeros(len(net))
        for rows in groups(week["tick"]):
            relative[rows] -= clipped[rows].mean()
            weight[rows] = 1.0 / len(net[rows])
        xx.append(week["features"])
        yy.append(np.column_stack((week["early"], net > 0, clipped, relative)))
        ww.append(weight)
    x, y, weights = np.concatenate(xx), np.concatenate(yy), np.concatenate(ww)
    if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing or invalid history")
    return x, y, weights / weights.mean()


def swap(obs):
    """Chronology placebo at prediction time. Keep aggregate flow and prices."""
    x = obs["features"].copy()
    start = len(BASE) + len(FLOW)
    for rows in groups(obs["tick"]):
        order = rows.start + np.lexsort((obs["asset"][rows], obs["turnover"][rows]))
        x[order, start:] = x[np.roll(order, 1), start:]
    return x


def predict(history, current):
    gbm = importlib.import_module("lightgbm")
    if gbm.__version__ != "4.6.0":
        raise RuntimeError("This experiment requires LightGBM 4.6.0")
    x, y, weights = examples(history)
    out = {arm: np.zeros((len(current["tick"]), 4)) for arm in ARMS}
    if not len(current["tick"]):
        return out
    altered = swap(current)
    for arm, d in (
        ("base", len(BASE)),
        ("flow", len(BASE) + len(FLOW)),
        ("full", len(COLUMNS)),
    ):
        source = gbm.Dataset(
            np.ascontiguousarray(x[:, :d]), weight=weights, params=dict(SETTINGS)
        )
        test = np.ascontiguousarray(current["features"][:, :d])
        for j in range(4):
            opts = {**SETTINGS, "objective": "binary" if j < 2 else "regression"}
            source.set_label(np.ascontiguousarray(y[:, j]))
            model = gbm.train(opts, source, num_boost_round=60)
            out[arm][:, j] = model.predict(test, num_threads=2)
            if arm == "full":
                out["swap"][:, j] = model.predict(altered, num_threads=2)
            del model
        del source
    return out


def combine(obs, heads):
    n = len(obs["tick"])
    if (
        heads.shape != (n, 4)
        or not np.isfinite(heads).all()
        or np.any(heads[:, :2] < 0)
        or np.any(heads[:, :2] > 1)
    ):
        raise ValueError("Invalid forecast")
    p, win, absolute, relative = heads.T
    est = np.empty(n)
    high = np.zeros(n, bool)
    rank = np.zeros(n, np.int16)
    top = np.zeros(n, bool)
    for rows in groups(obs["tick"]):
        est[rows] = 0.5 * (absolute[rows] + absolute[rows].mean() + relative[rows])
        high[rows] = p[rows] >= p[rows].mean()
        ordered = rows.start + np.lexsort((obs["asset"][rows], -est[rows]))
        rank[ordered] = np.arange(len(ordered)) + 1
        top[ordered[: (len(ordered) + 9) // 10]] = True
    return {
        "estimate": est,
        "p_early": p,
        "p_positive": win,
        "absolute": absolute,
        "relative": relative,
        "above": high,
        "rank": rank,
        "top": top,
    }


def assessment(history, raw):
    """Use only shadow forecasts for weeks which have already matured."""
    residual = []
    for rows in groups(history["tick"]):
        top = raw["top"][rows]
        residual.append((history["net"][rows][top] - raw["estimate"][rows][top]).mean())
    return {
        "residual": np.array(residual),
        "vol": history["features"][:, COLUMNS.index("vol24h")],
        "early": raw["p_early"],
        "change": history["change24"],
    }


def distribution(obs, raw, cal):
    """Empirical direction and central 80% band, conditional on prior forecast and risk."""
    data = {
        k: np.concatenate([v[k] for v in cal])
        for k in ("vol", "early", "change", "residual")
    }
    if any(len(data[k]) == 0 for k in data):
        raise ValueError("empty calibration")
    vol = np.quantile(data["vol"], [0.25, 0.5, 0.75])
    prior = np.quantile(data["early"], [1 / 3, 2 / 3])

    def cell(v, p):
        return np.searchsorted(vol, v) * 3 + np.searchsorted(prior, p)

    past = cell(data["vol"], data["early"])
    future = cell(obs["features"][:, COLUMNS.index("vol24h")], raw["p_early"])
    bounds = np.empty((len(future), 4))
    valid = np.isfinite(data["change"])
    if not valid.any():
        raise ValueError("no completed 24h price labels")
    for group in np.unique(future):
        sel = valid & (past == group)
        v = data["change"][sel if sel.sum() >= 50 else valid]
        bounds[future == group] = [*np.quantile(v, [0.1, 0.5, 0.9]), (v > 0).mean()]
    bias = min(0.0, float(data["residual"].mean()))
    return bounds, np.full(len(future), bias)


def transform(obs, heads, history, w):
    if set(history) != set(validation(w)):
        raise ValueError("correction requires the exact four prior weeks and embargo")
    raw = combine(obs, heads)
    bounds, bias = distribution(obs, raw, [history[k] for k in validation(w)])
    adjusted = raw["estimate"] + bias
    return {
        **raw,
        "shift": bias,
        "adjusted": adjusted,
        "approved": (adjusted > 0) & raw["top"] & raw["above"],
        **dict(zip(("q10", "q50", "q90", "p_up"), bounds.T, strict=True)),
    }


def identity(obs):
    h = hashlib.sha256()
    for k in ("tick", "asset", "features", "turnover"):
        a = np.ascontiguousarray(obs[k])
        h.update(repr((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def store_raw(dest: Path, w: int, obs, outputs):
    safe_npz(
        dest / "raw_forecasts" / weekfile(w),
        w=w,
        keys=identity(obs),
        train=list(training(w)),
        **outputs,
    )


def load_raw(dest: Path, w: int, obs):
    data = read_npz(dest / "raw_forecasts" / weekfile(w))
    if (
        data["keys"].item() != identity(obs)
        or int(data["w"]) != w
        or not np.array_equal(data["train"], list(training(w)))
    ):
        raise ValueError("Forecast does not match features or training schedule")
    return {k: data[k] for k in ARMS}


def load_predictions(dest: Path, w: int, obs, arm: str):
    data = read_npz(dest / "forecast" / arm / weekfile(w))
    if (
        data["keys"].item() != identity(obs)
        or int(data["week"]) != w
        or not np.array_equal(data["history"], list(validation(w)))
    ):
        raise ValueError("Mismatched model outputs")
    return data


def run(root: Path, dest: Path, first: int, stop: int):
    if not 0 <= first < stop <= 100:
        raise ValueError("Bad test range")
    cache: dict[int, Any] = {}

    def past(idx):
        if idx not in cache:
            cache[idx] = labeled(load_week(root, idx))
        return cache[idx]

    for w in range(first - 5, stop):
        # Recompute the five preceding shadow weeks even on a second split.
        for old in list(cache):
            if old < training(w).start:
                del cache[old]
        train = [past(u) for u in training(w)]
        obs = inputs(load_week(root, w))
        outputs = predict(train, obs)
        store_raw(dest, w, obs, outputs)
        if w >= first:
            correction = {u: load_raw(dest, u, past(u)) for u in validation(w)}
            for arm in ARMS:
                history = {
                    u: assessment(past(u), combine(past(u), correction[u][arm]))
                    for u in validation(w)
                }
                fitted = transform(obs, outputs[arm], history, w)
                safe_npz(
                    dest / "forecast" / arm / weekfile(w),
                    week=w,
                    history=list(validation(w)),
                    keys=identity(obs),
                    **fitted,
                )
        print(
            monday(w), "prior", len(train), "candidates", len(obs["tick"]), flush=True
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--stop", type=int, required=True)
    args = cli.parse_args()
    run(args.root, args.dest, args.first, args.stop)

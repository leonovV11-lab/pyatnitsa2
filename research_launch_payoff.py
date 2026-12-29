"""Forecast separate execution, conditional probability and cash magnitudes.

python research_launch_payoff.py ROOT --series standard
python research_launch_payoff.py ROOT --series transfer
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np

from research_launch_capacity_fit import checked, join, view_key
from research_launch_horizon import TICKS, relative
from research_launch_horizon_model import digest, forecast, history, view, window
from research_launch_model import SETTINGS, groups
from research_launch_panel import read_npz, safe_npz, weekfile
from research_launch_tail import write
from research_launch_transfer import ACTIVE, DAYS, fetch

FIELDS = (
    "p_fill",
    "p_win_if_filled",
    "mean_gain",
    "mean_loss",
    "p_positive",
    "expected_net",
)


def combine(parts):
    if (
        parts.ndim != 2
        or parts.shape[1] != 4
        or not np.isfinite(parts).all()
        or np.any(parts < 0)
        or np.any(parts[:, [0, 1, 3]] > 1)
    ):
        raise ValueError("payoff components outside their domains")
    f, p, g, loss = parts.T
    return np.column_stack((parts, f * p, f * (p * g - (1.0 - p) * loss)))


def predictors(x, c, *, clock=TICKS):
    market, asset = view(x, c, "spot", clock=clock)
    repeats = [s.stop - s.start for s in groups(x["tick"])]
    return np.column_stack((asset, np.repeat(market, repeats, axis=0)))


def batch(x, c, d):
    y = x["net"]
    filled = d["entry_cap"] > 0
    if (
        not np.array_equal(y, d["net"])
        or np.any(y[~filled] != 0)
        or not np.isfinite(y).all()
        or np.any(y < -1.0 - 1e-12)
    ):
        raise ValueError("inconsistent net or skipped purchase")
    _, weight = relative(x["tick"], y)
    return predictors(x, c), filled, y, weight


def tree(x, y, weight, test, binary):
    if (
        not len(y)
        or len(x) != len(y)
        or weight.shape != y.shape
        or not np.isfinite(y).all()
        or not (np.isfinite(weight) & (weight > 0)).all()
    ):
        raise ValueError("invalid or empty conditional sample")
    if np.all(y == y[0]):
        return np.full(len(test), y[0], float)
    gbm = importlib.import_module("lightgbm")
    if gbm.__version__ != "4.6.0":
        raise RuntimeError("archived study requires LightGBM 4.6.0")
    params = {**SETTINGS, "objective": "binary" if binary else "regression"}
    data = gbm.Dataset(
        np.ascontiguousarray(x),
        label=y.astype(float),
        weight=weight / weight.mean(),
        params=params,
    )
    model = gbm.train(params, data, num_boost_round=60)
    return model.predict(test, num_threads=2)


def predict(w, hist, x, c, *, clock=TICKS):
    span = window(w)
    if (
        set(hist) != set(span)
        or int(x["week"]) != w
        or any(int(hist[k][0]["week"]) != k for k in span)
    ):
        raise ValueError("training window or embargo violation")
    samples = [batch(*hist[u]) for u in span]
    a, filled, y, weights = (
        np.concatenate([block[j] for block in samples]) for j in range(4)
    )
    b = predictors(x, c, clock=clock)
    pos = filled & (y > 0)
    negative = filled & ~pos
    f = tree(a, filled, weights, b, True)
    p = tree(a[filled], pos[filled], weights[filled], b, True)
    win = tree(a[pos], y[pos], weights[pos], b, False)
    loss = tree(a[negative], -y[negative], weights[negative], b, False)
    return combine(
        np.column_stack((f, p, np.maximum(win, 0.0), np.clip(loss, 0.0, 1.0)))
    )


def examples(root, series):
    if series == "transfer":
        folder = root / "holdout13" / "study"
        pins = json.loads((folder / "manifest.json").read_bytes())
        for w in DAYS:
            x = fetch(folder, pins, w, "panel")
            z = fetch(folder, pins, w, "context")
            d = fetch(folder, pins, w, "support")
            yield w, join(x, d), z, d
    elif series == "standard":
        folder = root / "capacity13" / "panel"
        pins = json.loads((folder / "manifest_-16_103.json").read_bytes())
        for w, x, c in history(root):
            d = checked(folder, w, pins)
            yield w, join(x, d), {k: c[k] for k in ("keys", "week", "spot")}, d
    else:
        raise ValueError("unknown history")


def before_decisions(x):
    """The current test sample has no outcomes or execution prices."""
    return {
        k: x[k]
        for k in (
            "asset",
            "tick",
            "features",
            "momentum",
            "turnover",
            "background",
            "parent",
            "week",
            "select",
        )
    }


def evaluate_week(w, hist, x, c):
    current = before_decisions(x)
    span = window(w)
    previous = {u: hist[u] for u in span}
    predictions = {"payoff": predict(w, previous, current, c)}
    if w in ACTIVE:
        predictions.update(
            forecast(w, {u: previous[u][:2] for u in span}, current, c, spot_only=True)
        )
    return predictions


def source(root, series):
    return root / (
        "holdout13/study/manifest.json"
        if series == "transfer"
        else "capacity13/panel/manifest_-16_103.json"
    )


def train(root: Path, series):
    path = root / "payoff14" / "fit"
    span = ACTIVE if series == "transfer" else range(103)
    complete = {}
    hist = {}
    for w, x, c, d in examples(root, series):
        if w in span:
            p = evaluate_week(w, hist, x, c)
            f = path / weekfile(w)
            safe_npz(f, **p, keys=view_key(x), week=w, train=list(window(w)))
            complete[f.name] = digest(f)
            print("fitted", series, w, len(x["tick"]), flush=True)
        hist[w] = (x, c, {"net": x["net"], "entry_cap": d["entry_cap"]})
        hist.pop(w - 27, None)
    if len(complete) != len(span):
        raise ValueError("incomplete rolling test")
    write(
        path / (series + ".json"),
        {"sha256": complete, "training": digest(source(root, series))},
    )


def predictions(root, w, x, pins):
    f = root / "payoff14" / "fit" / weekfile(w)
    if digest(f) != pins[f.name]:
        raise ValueError("forecast hash changed")
    raw = read_npz(f)
    p = raw["payoff"]
    if (
        int(raw["week"]) != w
        or raw["train"].tolist() != list(window(w))
        or str(raw["keys"].item()) != view_key(x)
        or p.shape != (len(x["tick"]), len(FIELDS))
        or (w in ACTIVE) != ("spot" in raw)
    ):
        raise ValueError("misaligned predictions")
    np.testing.assert_allclose(combine(p[:, :4]), p, rtol=0, atol=1e-13)
    return raw


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--series", choices=("standard", "transfer"), required=True)
    args = p.parse_args()
    train(args.root, args.series)

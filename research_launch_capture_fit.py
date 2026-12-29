"""Two walk-forward payoff fits on all 30 historical decision times.

The two fits have identical samples, predictors, weights and fill probabilities.
The changed variable is the observed exit rule. Current outcomes never enter
the forecasting function. Training and scoring are disjoint by a full week.

python research_launch_capture_fit.py ROOT --series standard
python research_launch_capture_fit.py ROOT --series H
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_capacity_fit import view_key
from research_launch_capture import SPANS, TRAIN, reader
from research_launch_clock import CLOCK
from research_launch_horizon import relative
from research_launch_horizon_model import digest, window
from research_launch_panel import read_npz, safe_npz, weekfile
from research_launch_payoff import before_decisions, combine, predictors, tree
from research_launch_tail import write

MODELS = ("dense", "capture")


def evaluation(series):
    return range(SPANS[series][0][0], SPANS[series][-1][1])


def score(w, hist, test):
    if not any(w in evaluation(s) for s in SPANS):
        raise ValueError("unregistered test window")
    span = window(w)
    if set(hist) != set(span) or any(hist[u][0] != u for u in span):
        raise ValueError("week mismatch or missing embargo")
    a, filled, y, z, weights = (
        np.concatenate([hist[u][j] for u in span]) for j in range(1, 6)
    )
    if (
        a.ndim != 2
        or test.ndim != 2
        or a.shape[1] != test.shape[1]
        or not len(test)
        or filled.dtype.kind != "b"
        or any(t.shape != (len(a),) for t in (filled, y, z, weights))
        or not np.isfinite(y + z + weights).all()
        or np.any(weights <= 0)
        or min(y.min(), z.min()) < -1.0 - 1e-12
        or np.any(y[~filled] != 0)
        or np.any(z[~filled] != 0)
    ):
        raise ValueError("invalid historical outcomes")
    f = tree(a, filled, weights, test, True)
    result = {}
    for key, net in zip(MODELS, (y, z), strict=True):
        pos = filled & (net > 0)
        neg = filled & ~pos
        p = tree(a[filled], pos[filled], weights[filled], test, True)
        win = tree(a[pos], net[pos], weights[pos], test, False)
        loss = tree(a[neg], -net[neg], weights[neg], test, False)
        result[key] = combine(
            np.column_stack((f, p, np.maximum(win, 0), np.clip(loss, 0, 1)))
        )
    return result


def fit(root: Path, series):
    get, anchor = reader(root, series)
    out = root / "capture17" / "fit"
    hist = {}
    proof = {}
    for w in TRAIN[series]:
        x, d, c, revised = get(w)
        features = predictors(
            before_decisions(x),
            {k: c[k] for k in ("week", "keys", "spot")},
            clock=CLOCK,
        )
        if w in evaluation(series):
            p = score(w, {u: hist[u] for u in window(w)}, features)
            path = out / weekfile(w)
            safe_npz(path, week=w, train=list(window(w)), keys=view_key(x), **p)
            proof[path.name] = digest(path)
            print(
                "trained",
                w,
                len(features),
                "previous",
                sum(len(hist[u][1]) for u in window(w)),
                flush=True,
            )
        _, weight = relative(x["tick"], d["net"])
        hist[w] = (w, features, d["entry_cap"] > 0, d["net"], revised["net"], weight)
        hist.pop(w - 27, None)
    if set(proof) != {weekfile(w) for w in evaluation(series)}:
        raise ValueError("incomplete fit")
    write(out / (series + ".json"), {"panel": anchor, "sha256": proof})


def verified(root, series):
    get, anchor = reader(root, series)
    folder = root / "capture17" / "fit"
    log = json.loads((folder / (series + ".json")).read_bytes())
    pins = log["sha256"]
    if log["panel"] != anchor or set(pins) != {weekfile(w) for w in evaluation(series)}:
        raise ValueError("different capture study")

    def read(w):
        f = folder / weekfile(w)
        if w not in evaluation(series) or digest(f) != pins[f.name]:
            raise ValueError("changed capture forecast")
        x, d, c, revised = get(w)
        obj = read_npz(f)
        if (
            int(obj["week"]) != w
            or str(obj["keys"].item()) != view_key(x)
            or obj["train"].tolist() != list(window(w))
        ):
            raise ValueError("misaligned data or training weeks")
        for name in MODELS:
            p = obj[name]
            if p.shape != (len(x["tick"]), 6):
                raise ValueError("wrong forecast dimensions")
            np.testing.assert_allclose(combine(p[:, :4]), p, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(obj["capture"][:, 0], obj["dense"][:, 0])
        return x, d, c, revised, {k: obj[k] for k in MODELS}

    return read


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=tuple(SPANS), required=True)
    args = cli.parse_args()
    fit(args.root, args.series)

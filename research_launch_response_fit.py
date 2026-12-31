"""Locked V29 estimators. The off-line check re-fits from sealed training data.

No executable model deserialisation. The replay checks all three fit digests
and their training endpoints before it loads any test targets.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
from itertools import pairwise
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash
from research_launch_response_panel import FEATURES, TRAIN, panels
from research_launch_response_target import HORIZON
from research_launch_universe_data import read_json

SETTINGS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 512,
    "verbosity": -1,
    "num_threads": 1,
    "force_col_wise": True,
    "deterministic": True,
    "seed": 617,
    "metric": "None",
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
}
ROUNDS = 64
SELECTIONS = ("agreement", "median", "rank", "placebo")


def training(z, start, stop):
    require(
        (start, stop) in tuple(pairwise(TRAIN)),
        "unregistered training dates",
    )
    t = z["tick"]
    in_period = (t >= start) & (t < stop)
    mature = t + HORIZON <= stop
    require(
        np.array_equal(in_period & (z["fill"] >= 0), in_period & mature),
        "label crosses boundary",
    )
    keep = in_period & mature
    return z["X"][keep], np.clip(z["net"][keep], -0.1, 0.1)


def build(x, y):
    require(
        x.shape == (len(y), len(FEATURES))
        and len(y) > 0
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.max(np.abs(y)) <= 0.1,
        "invalid training matrix",
    )
    lib = importlib.import_module("lightgbm")
    if lib.__version__ != "4.6.0":
        raise RuntimeError("requires LightGBM 4.6.0")
    settings = SETTINGS.copy()
    ds = lib.Dataset(
        np.ascontiguousarray(x), label=y, params=settings, feature_name=list(FEATURES)
    )
    return lib.train(settings, ds, num_boost_round=ROUNDS)


def learn(root: Path, pin: str):
    doc = read_json(_root(root, "manifest.json"), pin)
    require(
        doc["stage"] == "train" and set(doc["previous_sha256"]) == {"year"},
        "foreign training data",
    )
    meta = []
    models = []
    for a, b in pairwise(TRAIN):
        matrices = []
        target = []
        for _, z in panels("train", root, pin):
            x, y = training(z, a, b)
            matrices.append(x)
            target.append(y)
            del z, x, y
        data = np.concatenate(matrices)
        truth = np.concatenate(target)
        del matrices, target
        model = build(data, truth)
        models.append(model)
        gain = model.feature_importance(importance_type="gain")
        meta.append(
            {
                "start": a,
                "stop": b,
                "n": len(truth),
                "mean_target": float(truth.mean()),
                "sha256": hashlib.sha256(model.model_to_string().encode()).hexdigest(),
                "gain": {k: float(v) for k, v in zip(FEATURES, gain, strict=True)},
            }
        )
        print(a, b, len(truth), meta[-1]["sha256"], flush=True)
        del data, truth
        gc.collect()
    require(sum(r["n"] for r in meta) == doc["settled"], "uncovered training values")
    return models, {
        "settings": SETTINGS,
        "rounds": ROUNDS,
        "lightgbm": "4.6.0",
        "previous_sha256": pin,
        "data_sha256": doc["previous_sha256"]["year"],
        "models": meta,
    }


def restore(train: Path, folder: Path, pin: str):
    doc = read_json(_root(folder, "manifest.json"), pin)
    models, receipt = learn(train, doc["previous_sha256"])
    require(receipt == doc, "mismatch during independent re-fit")
    return models, receipt


def score(models, x):
    require(
        len(models) == 3 and x.ndim == 2 and x.shape[1] == len(FEATURES),
        "three estimators required",
    )
    if len(x) == 0:
        return np.empty((0, 3))
    z = np.column_stack([m.predict(x, num_threads=1) for m in models])
    require(z.shape == (len(x), 3) and np.isfinite(z).all(), "invalid forecasts")
    return z


def choose(t, names, ids, pred, state):
    require(
        pred.shape == (len(ids), 3) and np.isfinite(pred).all(),
        "invalid forecast vector",
    )
    out: dict[str, list[int]] = {}
    middle = np.median(pred, axis=1)
    keys = [names[int(i)] for i in ids]
    rank = sorted(range(len(ids)), key=lambda j: (-middle[j], keys[j]))
    for k in SELECTIONS:
        last = state[k]
        cap = len(out["agreement"]) if k == "placebo" else 2
        order = rank
        if k == "placebo" and cap:
            order = sorted(
                rank,
                key=lambda j: hashlib.sha256(
                    f"v29|{t}|{keys[j]}".encode("ascii")
                ).digest(),
            )
        picks = []
        out[k] = picks
        for j in order:
            if len(picks) == cap:
                break
            i = int(ids[j])
            if i in last and t - last[i] < 72:
                continue
            if k == "agreement" and not (pred[j] > 0).all():
                continue
            if k == "median" and middle[j] <= 0:
                continue
            picks.append(j)
            last[i] = t
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training", type=Path)
    p.add_argument("pin")
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    folder = _root(a.folder.parent, a.folder.name)
    require(
        not folder.exists() or not any(folder.iterdir()), "fresh destination required"
    )
    folder.mkdir(parents=True, exist_ok=True)
    _, meta = learn(a.training, a.pin)
    _save(folder / "manifest.json", meta)
    print(file_hash(folder / "manifest.json"))


if __name__ == "__main__":
    main()

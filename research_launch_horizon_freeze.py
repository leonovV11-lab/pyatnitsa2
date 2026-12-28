"""Separate the six known days from the last, newly acquired archival day.

python research_launch_horizon_freeze.py ROOT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import research_launch_extension as stub
import research_launch_learn as v8
from research_launch_cash_fit import location
from research_launch_context import stack, universe
from research_launch_horizon import TICKS, assemble
from research_launch_horizon_model import digest, forecast, get, window
from research_launch_model import identity
from research_launch_panel import WEEK, load_week, read_npz, safe_npz
from research_launch_tail import write


def background(root, w, obs):
    times, _, part, _, bg = universe(location(root, w), w, w + 1)
    if part[0][1] != obs["parent"]:
        raise ValueError("changed observation keys")
    return {"week": w, "keys": np.array(part[0][1]), "spot": stack(bg, times.shape)}


def inputs(root):
    names, targets, summary = stub.inventory(root)
    folder = root / "stub10" / "daily"
    pins, _ = stub.daily._download(folder, targets, summary)
    ids, x, _ = stub.matrix(root, names, folder, targets, pins)
    rows = load_week(location(root, 103), 103)
    np.testing.assert_array_equal(names, rows["names"])
    return assemble(rows, x[: WEEK + TICKS[-1]], ids, prediction_only=True)


def freeze(root):
    horizon = root / "horizon12"
    folder = horizon / "panel"
    pins = json.loads((folder / "manifest_-16_103.json").read_bytes())
    features = root / "extra8" / "context"
    ctx = v8.context_hash(features)[1]
    past = v8.context_hash(root / "context8")[1]
    z = v8.read_context(features, 102, ctx)
    np.testing.assert_array_equal(
        z["spot"], background(root, 102, get(folder, 102, pins))["spot"]
    )
    hist = {}
    for u in window(103):
        c = (
            v8.read_context(features, u, ctx)
            if u >= 100
            else v8.read_context(root / "context8", u, past)
        )
        hist[u] = (get(folder, u, pins), c)
    x = inputs(root)
    c = background(root, 103, x)
    p = forecast(103, hist, x, c)
    path = horizon / "frozen.npz"
    payload = {**x, **p, "market": c["spot"], "train": list(window(103))}
    if path.exists():
        stored = read_npz(path)
        if set(payload) != set(stored):
            raise ValueError("changed schema")
        for k, v in payload.items():
            np.testing.assert_array_equal(stored[k], v)
    else:
        safe_npz(path, **payload)
    report = {
        "week": 103,
        "rows": len(x["asset"]),
        "inputs": identity(x),
        "forecast_sha256": digest(path),
        "train": list(window(103)),
        "stub_sha256": digest(root / "stub10" / "audit.json"),
        "panels": digest(folder / "manifest_-16_103.json"),
    }
    receipt = horizon / "frozen.json"
    if receipt.exists() and json.loads(receipt.read_bytes()) != report:
        raise ValueError("changed sources")
    write(receipt, report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    freeze(parser.parse_args().root)

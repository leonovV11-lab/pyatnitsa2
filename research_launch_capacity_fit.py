"""Single rolling V13 fit on volume-constrained historical outcomes.

python research_launch_capacity_fit.py ROOT
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research_launch_horizon_model import digest, forecast, history, window
from research_launch_model import identity
from research_launch_panel import read_npz, safe_npz, weekfile
from research_launch_tail import write


def join(x, d):
    n = len(x["tick"])
    if (
        int(d["week"]) != int(x["week"])
        or str(d["keys"].item()) != identity(x)
        or d["flow"].shape != (n, 4)
        or d["net"].shape != (n,)
        or not np.isfinite(d["net"]).all()
        or not np.isfinite(d["flow"]).all()
        or not np.allclose(
            d["budget"], np.minimum(0.001 * x["turnover"], 100.0), rtol=1e-12, atol=1e-9
        )
    ):
        raise ValueError("changed label, budget or feature geometry")
    base = {
        k: x[k].copy()
        for k in (
            "week",
            "tick",
            "asset",
            "early",
            "parent",
            "select",
            "turnover",
            "reference",
            "names",
            "momentum",
            "background",
        )
    }
    return {
        **base,
        "features": np.column_stack((x["features"], d["flow"])),
        "net": d["net"].copy(),
    }


def view_key(x):
    """Fingerprint predictors, including the two movement layers, never outcomes."""
    h = hashlib.sha256(identity(x).encode())
    for k in ("reference", "momentum", "background", "names", "parent", "select"):
        v = np.ascontiguousarray(x[k])
        h.update(repr((v.dtype.str, v.shape)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def read_prediction(file, x, pins):
    w = int(x["week"])
    if digest(file) != pins[file.name]:
        raise ValueError("changed estimates")
    raw = read_npz(file)
    p = raw["spot"]
    if (
        int(raw["week"]) != w
        or str(raw["keys"].item()) != view_key(x)
        or raw["train"].tolist() != list(window(w))
        or p.shape != (len(x["tick"]), 4)
        or not np.isfinite(p).all()
        or np.any((p[:, :2] < 0) | (p[:, :2] > 1))
    ):
        raise ValueError("wrong time, input alignment or prediction")
    return p


def checked(folder, w, pins):
    file = folder / weekfile(w)
    if digest(file) != pins[file.name]["sha256"]:
        raise ValueError("changed execution assumptions")
    data = read_npz(file)
    if int(data["week"]) != w or len(data["net"]) != pins[file.name]["rows"]:
        raise ValueError("wrong week in execution assumptions")
    return data


def fit(root: Path):
    base = root / "capacity13"
    folder = base / "panel"
    manifest = folder / "manifest_-16_103.json"
    pins = json.loads(manifest.read_bytes())
    estimates = {}
    hist = {}
    for w, obs, c in history(root):
        d = checked(folder, w, pins)
        x = join(obs, d)
        # This arm shares no external features with V8-world.
        z = {k: c[k] for k in ("week", "keys", "spot")}
        if w >= 0:
            for key in list(hist):
                if key < window(w).start:
                    del hist[key]
            p = forecast(w, {u: hist[u] for u in window(w)}, x, z, spot_only=True)[
                "spot"
            ]
            file = base / "fit" / weekfile(w)
            safe_npz(file, week=w, spot=p, keys=view_key(x), train=list(window(w)))
            estimates[file.name] = digest(file)
            print("trained", w, len(p), flush=True)
        hist[w] = (x, z)
    write(
        base / "fit" / "manifest.json",
        {"panels": digest(manifest), "sha256": estimates},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    fit(parser.parse_args().root)

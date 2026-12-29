"""Rolling spot and external-factor forecasts for the preregistered V12.

python research_launch_horizon_model.py ROOT
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import research_launch_learn as v8
from research_launch_horizon import TICKS, relative
from research_launch_model import groups, identity, training
from research_launch_panel import STEP, read_npz, safe_npz, weekfile
from research_launch_tail import write

ARMS = {"spot": "tape", "world": "all"}


def window(w):
    if -113 <= w < -93:
        return range(max(-129, w - 27), w - 1)
    if -43 <= w < -31:
        from research_launch_transfer import history as transfer_window

        return transfer_window(w)
    if w == 103:
        return range(76, 102)
    if not 0 <= w < 103:
        raise ValueError("outside the registered study")
    return training(w)


def labels(x):
    """One observation per timestamp for the market and unit weight per set of peers."""
    t = x["tick"]
    net = x["net"]
    rel, weight = relative(t, net)
    y = np.column_stack((x["early"], net > 0, rel))
    market = np.array(
        [(y[s, 0].mean(), y[s, 1].mean(), net[s].mean()) for s in groups(t)]
    )
    return market, y, weight


def view(x, c, arm, *, clock=TICKS):
    """Strict allow-list. No current or future outcome fields."""
    if int(c["week"]) != int(x["week"]) or str(c["keys"].item()) != str(
        np.asarray(x["parent"]).item()
    ):
        raise ValueError("panel and context do not match")
    t = x["tick"]
    mask = x["select"]
    if (
        not len(t)
        or mask.dtype.kind != "b"
        or mask.sum() != len(t)
        or clock not in (TICKS, tuple(range(0, 1440, STEP)))
        or not np.isin(t, clock).all()
        or np.any(np.diff(t) < 0)
    ):
        raise ValueError("invalid clock")
    first = []
    for s in groups(t):
        if len(np.unique(x["asset"][s])) != s.stop - s.start:
            raise ValueError("repeated symbol")
        first.append(s.start)
    kind = ARMS[arm]
    mat = np.column_stack(
        (
            v8.market(c, kind)[t[first] // STEP],
            x["background"][first],
            x["momentum"][first, -1],
        )
    )
    local = np.column_stack(
        (x["features"], x["momentum"], *(c[k][mask] for k in v8.asset_columns(kind)))
    )
    if np.isinf(mat).any() or np.isinf(local).any():
        raise ValueError("invalid predictors")
    return mat, local


def forecast(w, hist, x, c, *, spot_only=False):
    span = window(w)
    if (
        set(hist) != set(span)
        or int(x["week"]) != w
        or any(int(hist[u][0]["week"]) != u for u in span)
    ):
        raise ValueError("bad training boundary or embargo")
    batch = [hist[u] for u in span]
    targets = [labels(r) for r, _ in batch]
    base, y, weight = (np.concatenate([a[i] for a in targets]) for i in range(3))
    results = {}
    for name in ("spot",) if w == 103 or spot_only else ARMS:
        current, coins = view(x, c, name)
        features = [view(r, z, name) for r, z in batch]
        market, local = (np.concatenate([a[i] for a in features]) for i in range(2))
        common = np.zeros((v8.PER, 3))
        common[np.unique(x["tick"]) // STEP] = v8.ridge(market, base, current)
        raw = v8.trees(local, y, weight / weight.mean(), coins)
        results[name] = v8.attach(x, raw, common)
    return results


def digest(path):
    if path.is_symlink():
        raise ValueError("unexpected link")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get(folder, w, pins):
    file = folder / weekfile(w)
    if digest(file) != pins[file.name]["sha256"]:
        raise ValueError("horizon panel changed")
    rows = read_npz(file)
    if int(rows["week"]) != w or len(rows["tick"]) != pins[file.name]["rows"]:
        raise ValueError("unexpected horizon file")
    return rows


def history(root):
    folder = root / "horizon12" / "panel"
    pins = json.loads((folder / "manifest_-16_103.json").read_bytes())
    ctx = {}
    for w in range(-16, 103):
        z = root / "context8" if w < 100 else root / "extra8" / "context"
        if z not in ctx:
            ctx[z] = v8.context_hash(z)[1]
        yield w, get(folder, w, pins), v8.read_context(z, w, ctx[z])


def run(root: Path):
    directory = root / "horizon12"
    folder = directory / "fit"
    results = {}
    hist = {}
    for w, x, c in history(root):
        if w >= 0:
            for key in list(hist):
                if key < window(w).start:
                    del hist[key]
            p = forecast(w, {u: hist[u] for u in window(w)}, x, c)
            file = folder / weekfile(w)
            safe_npz(file, **p, week=w, train=list(window(w)), keys=identity(x))
            results[file.name] = digest(file)
            print("fit", w, len(x["tick"]), flush=True)
        hist[w] = (x, c)
    write(
        folder / "manifest.json",
        {
            "panels": digest(directory / "panel" / "manifest_-16_103.json"),
            "context": [
                v8.context_hash(s)[0]
                for s in (root / "context8", root / "extra8" / "context")
            ],
            "sha256": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)

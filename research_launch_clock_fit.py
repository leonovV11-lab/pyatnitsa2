"""Score denser decisions with unchanged rolling V14 training data.

python research_launch_clock_fit.py ROOT --series standard
python research_launch_clock_fit.py ROOT --series transfer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_capacity_fit import join, view_key
from research_launch_clock import CLOCK, read
from research_launch_horizon import TICKS
from research_launch_horizon_model import digest, window
from research_launch_panel import read_npz, safe_npz, weekfile
from research_launch_payoff import (
    before_decisions,
    combine,
    examples,
    predict,
    predictions,
    source,
)
from research_launch_tail import write
from research_launch_transfer import ACTIVE


def matched(w, hist, x, z, locked):
    values = predict(w, hist, before_decisions(x), z, clock=CLOCK)
    base = np.isin(x["tick"], TICKS)
    # The locked rows are used only as a consistency test. Never substitute
    # their values if any comparison fails.
    np.testing.assert_array_equal(values[base], locked)
    return values


def reader(root, series):
    folder = root / "clock15" / "panel"
    path = folder / (series + ".json")
    pins = json.loads(path.read_bytes())
    return folder, path, pins


def train(root: Path, series):
    path = root / "clock15" / "fit"
    ref = root / "payoff14" / "fit" / (series + ".json")
    meta = json.loads(ref.read_bytes())
    if meta["training"] != digest(source(root, series)):
        raise ValueError("different reference panel")
    folder, manifest, pins = reader(root, series)
    span = ACTIVE if series == "transfer" else range(103)
    if set(pins) != {weekfile(w) for w in span}:
        raise ValueError("missing clock observations")
    hist = {}
    results = {}
    for w, mid, c, d in examples(root, series):
        if w in span:
            file = weekfile(w)
            rows, support, z = read(folder, w, pins[file])
            full = join(rows, support)
            ref_p = predictions(root, w, mid, meta["sha256"])["payoff"]
            # Keep training on the original five decision times. Current-day
            # dense observations are never appended to the training history.
            previous = {u: hist[u] for u in window(w)}
            p = matched(
                w, previous, full, {k: z[k] for k in ("week", "keys", "spot")}, ref_p
            )
            safe_npz(
                path / file,
                week=w,
                keys=view_key(full),
                train=list(window(w)),
                forecast=p,
            )
            results[file] = digest(path / file)
            print("same midnight forecasts", w, len(ref_p), "of", len(p), flush=True)
        hist[w] = (mid, c, {"net": mid["net"], "entry_cap": d["entry_cap"]})
        hist.pop(w - 27, None)
    if set(results) != set(pins):
        raise ValueError("unverified predictions")
    write(
        path / (series + ".json"),
        {
            "training": meta["training"],
            "reference": digest(ref),
            "panels": digest(manifest),
            "sha256": results,
        },
    )


def verified(root, series):
    folder, manifest, pins = reader(root, series)
    dest = root / "clock15" / "fit"
    meta = json.loads((dest / (series + ".json")).read_bytes())
    if (
        meta["training"] != digest(source(root, series))
        or meta["panels"] != digest(manifest)
        or meta["reference"] != digest(root / "payoff14" / "fit" / (series + ".json"))
    ):
        raise ValueError("changed forecast inputs or previous study")

    def get(w):
        file = weekfile(w)
        x, d, c = read(folder, w, pins[file])
        rows = join(x, d)
        if digest(dest / file) != meta["sha256"][file]:
            raise ValueError("changed forecast file")
        raw = read_npz(dest / file)
        p = raw["forecast"]
        if (
            int(raw["week"]) != w
            or raw["train"].tolist() != list(window(w))
            or str(raw["keys"].item()) != view_key(rows)
            or p.shape != (len(x["tick"]), 6)
        ):
            raise ValueError("misaligned forecasts")
        np.testing.assert_allclose(combine(p[:, :4]), p, rtol=0, atol=1e-13)
        return rows, d, c, p

    return get


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=("standard", "transfer"), required=True)
    args = cli.parse_args()
    train(args.root, args.series)

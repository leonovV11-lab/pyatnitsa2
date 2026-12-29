"""Archived data for the separate V16/H historical series.

python research_launch_selection_history.py ROOT prepare
python research_launch_selection_history.py ROOT fit
No new URLs are fetched. H has its own price columns and no shared model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_capacity_fit import join, view_key
from research_launch_clock import CLOCK, read, store
from research_launch_clock_fit import matched
from research_launch_horizon_model import digest, window
from research_launch_panel import WEEK, mark_data, read_npz, safe_npz, weekfile
from research_launch_payoff import before_decisions, combine, predict
from research_launch_tail import write
from research_launch_transfer import interval, sample

HISTORY = range(-129, -93)
HOURS = range(-113, -93)


def source(folder, w, pin, kind):
    if w not in HISTORY or pin["week"] != w or kind not in ("dense", "midnight"):
        raise ValueError("outside H history")
    return read(folder / kind, w, pin[kind])


def price_marks(folder, w, pin):
    if (
        w not in HOURS
        or pin["week"] != w
        or digest(folder / "mark" / weekfile(w)) != pin["marks"]
    ):
        raise ValueError("changed H quotes")
    return mark_data(folder, w)


def save_week(folder, w, names, ids, x, sha):
    if w not in HISTORY:
        raise ValueError("unregistered H week")
    mid = sample(w, names, ids, x)
    pin = {
        "week": w,
        "source": sha,
        "midnight": store(folder / "midnight", w, mid, mid),
    }
    if w in HOURS:
        data = sample(w, names, ids, x, clock=CLOCK)
        pin["dense"] = store(folder / "dense", w, data, mid)
        f = folder / "mark" / weekfile(w)
        safe_npz(f, ids=ids, marks=x[WEEK:, :, 3], week=w)
        pin["marks"] = digest(f)
        np.testing.assert_array_equal(
            price_marks(folder, w, pin)["marks"], x[WEEK:, :, 3]
        )
    receipt = folder / "proof" / weekfile(w).replace(".npz", ".json")
    receipt.parent.mkdir(exist_ok=True, parents=True)
    write(receipt, pin)
    return pin


def prepare(root: Path):
    from research_launch_holdout_data import Archive

    archive = Archive(root, series="H")
    folder = root / "selection16" / "archive"
    first = HISTORY.start
    index = {}
    for w in HISTORY:
        proof = folder / "proof" / weekfile(w).replace(".npz", ".json")
        if not proof.is_file():
            break
        rec = json.loads(proof.read_bytes())
        if rec["source"] != archive.source_sha256:
            raise ValueError("changed H inventory")
        source(folder, w, rec, "midnight")
        if w in HOURS:
            source(folder, w, rec, "dense")
            price_marks(folder, w, rec)
        index[weekfile(w)] = rec
        first = w + 1
    for a in range(first, HISTORY.stop, 3):
        n = min(3, HISTORY.stop - a)
        names, ids, x = interval(archive, a, n)
        for j in range(n):
            w = a + j
            rec = save_week(
                folder,
                w,
                names,
                ids,
                x[j * WEEK : (j + 2) * WEEK],
                archive.source_sha256,
            )
            index[weekfile(w)] = rec
            print(
                "H",
                w,
                rec["midnight"]["rows"],
                rec.get("dense", {}).get("rows", 0),
                flush=True,
            )
        del x
    if set(index) != {weekfile(w) for w in HISTORY}:
        raise ValueError("incomplete H")
    write(folder / "manifest.json", index)


def features(folder, w, pins, kind):
    x, d, c = source(folder, w, pins[weekfile(w)], kind)
    return join(x, d), c, d


def fit(root: Path):
    folder = root / "selection16" / "archive"
    path = folder / "manifest.json"
    pins = json.loads(path.read_bytes())
    hist = {}
    result = {}
    for w in HISTORY:
        mid, z, d = features(folder, w, pins, "midnight")
        if w in HOURS:
            past = {k: hist[k] for k in window(w)}
            p = predict(w, past, before_decisions(mid), z)
            dense, c, _ = features(folder, w, pins, "dense")
            preds = matched(w, past, dense, c, p)
            dest = folder / "fit" / weekfile(w)
            safe_npz(
                dest,
                week=w,
                keys=view_key(dense),
                forecast=preds,
                train=list(window(w)),
            )
            result[dest.name] = digest(dest)
            print("H fit", w, len(p), len(preds), flush=True)
        hist[w] = (mid, z, {"net": mid["net"], "entry_cap": d["entry_cap"]})
        hist.pop(w - 27, None)
    write(folder / "fit" / "manifest.json", {"sha256": result, "panel": digest(path)})


def frozen(root):
    folder = root / "selection16" / "archive"
    path = folder / "manifest.json"
    pins = json.loads(path.read_bytes())
    receipt = json.loads((folder / "fit" / "manifest.json").read_bytes())
    if (
        digest(path) != receipt["panel"]
        or set(pins) != {weekfile(w) for w in HISTORY}
        or set(receipt["sha256"]) != {weekfile(w) for w in HOURS}
    ):
        raise ValueError("unverified H manifest")

    def inputs(w):
        if w not in HOURS:
            raise ValueError("outside H forecast period")
        x, c, d = features(folder, w, pins, "dense")
        f = folder / "fit" / weekfile(w)
        if digest(f) != receipt["sha256"][f.name]:
            raise ValueError("changed H predictions")
        data = read_npz(f)
        p = data["forecast"]
        if (
            int(data["week"]) != w
            or data["train"].tolist() != list(window(w))
            or str(data["keys"].item()) != view_key(x)
            or p.shape != (len(x["tick"]), 6)
        ):
            raise ValueError("wrong H forecast alignment")
        np.testing.assert_allclose(combine(p[:, :4]), p, rtol=0, atol=1e-13)
        return x, d, c, p

    def marks(w):
        return price_marks(folder, w, pins[weekfile(w)])

    return inputs, marks


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action", choices=("prepare", "fit"))
    args = cli.parse_args()
    (prepare if args.action == "prepare" else fit)(args.root)

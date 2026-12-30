"""Rebuild barrier outcomes, including cross-boundary paths, without fitting.

All execution inputs are drawn from the checked historical panels. Forecasts
and realized returns of other policies never enter the feature matrix.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_features import LIFE, STEP
from research_launch_adaptive_fit import TRAIN
from research_launch_adaptive_verify import TABLES, require
from research_launch_barrier_event import LABELS, single
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash
from research_launch_flow_history import Panel, calendar, panels
from research_launch_holdout_data import _file
from research_launch_okx_source import active, sha
from research_launch_panel import safe_npz

KEYS = ("tick", "asset", "price", "limit")
FACTORS = (*KEYS, "hour", "beta", "trail", "x", "flow")


def read_data(folder: Path, pin: str, series: str, fields: tuple[str, ...]):
    if not set(fields) <= set(FACTORS) | {"fill", "change"}:
        raise ValueError("unregistered input columns")
    body = _read(_file(_root(folder, "summary.json")), 300_000)
    require(sha(body) == pin, "different public study")
    doc = json.loads(body, object_pairs_hook=_object)
    _, start, stop = calendar(series)
    require(
        doc["series"] == series
        and doc["primary"] == "flow"
        and doc["first"] == stamp(start)
        and doc["stop"] == stamp(stop)
        and set(doc["sha256"]) == TABLES,
        "wrong market schedule",
    )
    parts = []
    for f in ("training.npz", "forecasts.npz"):
        path = _file(_root(folder, f))
        require(file_hash(path) == doc["sha256"][f], "modified input")
        with ZipFile(path) as z:
            require(
                len(set(z.namelist())) == len(z.filelist) <= 72
                and sum(k.file_size for k in z.filelist) < 400_000_000,
                "unexpected NPZ archive",
            )
        with np.load(path, allow_pickle=False) as block:
            if tuple(block["names"]) != tuple(active()):
                raise ValueError("invalid asset clock")
            parts.append({k: block[k] for k in fields})
    return {k: np.concatenate((parts[0][k], parts[1][k])) for k in fields}


def measure(start: int, stop: int, segments: Iterable[Panel], z: dict, progress=None):
    t = z["tick"]
    asset = z["asset"]
    if (
        not len(t)
        or not np.all((t >= start - TRAIN) & (t < stop) & (t % STEP == 0))
        or not np.all((asset >= 0) & (asset < 10000))
        or np.any(np.diff(t * 10000 + asset) <= 0)
    ):
        raise ValueError("unordered candidates")
    labels = {
        k: np.full(len(t), -1, np.int64)
        if k in ("trigger", "last", "left")
        else np.full(len(t), np.nan)
        for k in LABELS
    }
    cursor = 0
    next_date = start
    names = None
    for panel in segments:
        if (
            next_date != panel.start
            or not panel.start < panel.stop <= stop
            or asset.max() >= len(panel.names)
            or (names is not None and names != panel.names)
        ):
            raise ValueError("missing panel or altered instrument order")
        names = panel.names
        first = panel.stop - len(panel.raw)
        end = int(np.searchsorted(t, panel.stop - LIFE, side="right"))
        for j in range(cursor, end):
            r = int(t[j]) - first
            if r < 0:
                raise ValueError("truncated crossing")
            i = int(asset[j])
            trial = single(
                panel.grids[i],
                float(z["price"][j]),
                min(100.0, float(z["limit"][j])),
                panel.raw[r : r + LIFE, i],
            )
            for k, values in labels.items():
                values[j] = getattr(trial, k)
        cursor = end
        next_date = panel.stop
        if progress:
            progress(panel.stop, cursor)
        del panel
    if next_date != stop or cursor != int((t + LIFE <= stop).sum()):
        raise ValueError("incorrect horizon")
    require(
        np.array_equal(np.isfinite(labels["event"]), labels["fill"] == 1),
        "incorrect purchase flag",
    )
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=("D", "T"))
    p.add_argument("source", type=Path)
    p.add_argument("pin")
    p.add_argument("history", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    path = _root(a.output.parent, a.output.name)
    if path.exists() and any(path.iterdir()):
        raise ValueError("use a new target folder")
    series = a.series
    _, start, stop = calendar(series)
    z = read_data(a.source, a.pin, series, (*KEYS, "fill", "change"))
    # V22 fill and price-change fields are reserved for the final consistency
    # check of the unchanged entry rules, never provided to measure() or fit().
    past = {k: z[k] for k in KEYS}
    result = measure(
        start,
        stop,
        panels(a.history, series),
        past,
        lambda t, n: print(stamp(t), n, flush=True),
    )
    for name in ("fill", "change"):
        require(
            np.array_equal(result[name], z[name], equal_nan=True),
            "inconsistent V22 " + name,
        )
    path.mkdir(parents=True, exist_ok=True)
    dest = path / "outcomes.npz"
    safe_npz(dest, **result, tick=z["tick"], asset=z["asset"])
    row = {
        "series": series,
        "start": stamp(start),
        "stop": stamp(stop),
        "source": a.pin,
        "rows": len(z["tick"]),
        "known": int(np.isfinite(result["fill"]).sum()),
        "bought": int((result["fill"] == 1).sum()),
        "sha256": file_hash(dest),
    }
    _save(path / "receipt.json", row)
    print(row)


if __name__ == "__main__":
    main()

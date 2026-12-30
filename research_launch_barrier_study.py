"""Replay previously frozen OKX spot forecasts against the next market bars.

The trading loop has a column allowlist. Outcome columns only enter the
quality report after completion of all five independent historical ledgers.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Iterable
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_data import WARM_COUNT
from research_launch_adaptive_features import LIFE, STEP
from research_launch_adaptive_fit import ranked
from research_launch_adaptive_study import mean, performance
from research_launch_adaptive_verify import require
from research_launch_barrier_event import ARMS, BarrierBook
from research_launch_barrier_fit import COLUMNS
from research_launch_barrier_scores import METHODS, PINS
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_flow_controls import at
from research_launch_flow_history import Panel, calendar, panels
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_okx_book import AMOUNT
from research_launch_okx_source import active, sha
from research_launch_panel import safe_npz

BASE_FIELDS = ("tick", "asset", "price", "hour", "limit", "trail", "beta", "x", "refit")
PLAN = ("p_win", "p_hit", "p_fill", "expected", "score", "rank", "all_rank")
LEDGERS = ("orders", "fills", "exits", "deals", "days", "inventory")
TABLES = {k + ".csv" for k in (*LEDGERS, "cuts")} | {"equity.npz", "record.json", *PINS}


def prefix(k):
    return "" if k == "main" else k + "_"


def select(z):
    market = {k: z[k] for k in BASE_FIELDS}
    for method in METHODS:
        market.update({prefix(method) + k: z[prefix(method) + k] for k in PLAN})
    return market


def load_plan(path: Path, series: str, pin: str):
    _, start, stop = calendar(series)
    record = _read(_file(_root(path, "record.json")), 10000)
    require(sha(record) == pin, "incorrect forecast record")
    info = json.loads(record, object_pairs_hook=_object)
    require(
        info["series"] == series
        and info["start"] == stamp(start)
        and info["stop"] == stamp(stop)
        and set(info["sha256"]) == set(PINS),
        "wrong forecast register",
    )
    for k in PINS:
        require(
            file_hash(_file(_root(path, k))) == info["sha256"][k], "modified estimate"
        )
    inputs = path / "forecasts.npz"
    with ZipFile(inputs) as z:
        require(
            len(set(z.namelist())) == len(z.filelist) <= 72
            and sum(f.file_size for f in z.filelist) <= 400_000_000,
            "invalid predictions",
        )
    with np.load(inputs, allow_pickle=False) as block:
        require(tuple(block["names"]) == tuple(active()), "changed assets")
        data = select(block)
    require(len(data["tick"]) == info["rows"], "incomplete decisions")
    return data, info["sha256"]


def estimate(z, method, sl):
    d = {k: z[prefix(method) + k][sl] for k in PLAN}
    expect = d["expected"]
    limit = z["limit"][sl]
    if not np.all(np.isfinite(limit) & (limit > 0)):
        raise ValueError("bad amount")
    score = expect * np.minimum(100.0, limit)
    require(
        np.array_equal(score, d["score"], equal_nan=True) and not np.isinf(score).any(),
        "invalid score",
    )
    ok = np.isfinite(score)
    for k in ("p_fill", "p_hit", "p_win"):
        p = d[k]
        require(
            np.array_equal(ok, np.isfinite(p))
            and np.isnan(p[~ok]).all()
            and ((p[ok] >= 0) & (p[ok] <= 1)).all(),
            "invalid probability",
        )
    require(
        np.array_equal(d["rank"], ranked(score, score > 0))
        and np.array_equal(d["all_rank"], ranked(score, ok)),
        "invalid ordering",
    )
    return d


def replay(
    start: int,
    stop: int,
    segments: Iterable[Panel],
    predictions: dict,
    names: tuple[str, ...],
    progress=None,
):
    z = select(predictions)
    t = z["tick"]
    i = z["asset"]
    n = len(names)
    if (
        start >= stop
        or (stop - start) % DAY
        or not n
        or not np.issubdtype(t.dtype, np.integer)
        or not np.issubdtype(i.dtype, np.integer)
        or any(len(a) != len(t) for a in z.values())
        or np.any(t < start)
        or np.any(t >= stop)
        or np.any((t - start) % STEP)
        or np.any(i < 0)
        or np.any(i >= n)
        or np.any(np.diff(t.astype(np.int64) * n + i) <= 0)
        or not np.array_equal(z["refit"], start + (t - start) // DAY * DAY)
    ):
        raise ValueError("invalid input clock or instrument")
    books: dict[str, BarrierBook] = {}
    cuts = []
    cursor = start
    terms = None
    for panel in segments:
        if (
            panel.start != cursor
            or not cursor < panel.stop <= stop
            or (panel.stop - cursor) % DAY
            or panel.names != names
            or panel.raw.shape != (WARM_COUNT + panel.stop - cursor, n, 7)
            or len(panel.grids) != n
        ):
            raise ValueError("discontinuous price history")
        if not books:
            terms = panel.grids
            books = {k: BarrierBook(k, names, panel.grids, start, stop) for k in ARMS}
        require(terms == panel.grids, "changed grid")
        for when in range(cursor, panel.stop, STEP):
            if progress and (when - start) % DAY == 0:
                progress(when)
            q, sl = at(z, when, names)
            plans = {k: estimate(z, k, sl) for k in METHODS}
            cut = {
                "tick": when,
                "msk": stamp(when),
                "eligible": len(q.ids),
                "listed": n,
                "edge": int(when + LIFE > stop),
                "refit": start + (when - start) // DAY * DAY,
            }
            for k, p in plans.items():
                cut[prefix(k) + "ranked"] = int(np.count_nonzero(p["rank"]))
                cut[prefix(k) + "scored"] = int(np.count_nonzero(p["all_rank"]))
            cuts.append(cut)
            r = WARM_COUNT + when - panel.start
            for arm, b in books.items():
                b.step(
                    q, plans[arm if arm in METHODS else "main"], panel.raw[r : r + STEP]
                )
        cursor = panel.stop
        del panel
    require(
        cursor == stop and sum(c["eligible"] for c in cuts) == len(t),
        "unfinished replay",
    )
    return books, cuts


def samples(z, mask, stop):
    edge = z["tick"] + LIFE > stop
    known = mask & ~edge & np.isfinite(z["net"])
    valid = known & np.isfinite(z["expected"])
    paid = valid & (z["fill"] == 1)
    hit = z["event"][paid] == 1
    win = z["net"][paid] > 0
    out = {
        "rows": int(mask.sum()),
        "edge": int((mask & edge).sum()),
        "known": int(known.sum()),
        "scored": int(valid.sum()),
        "filled": int(paid.sum()),
        "target": int(hit.sum()),
        "stop": int((z["event"][paid] == -1).sum()),
        "wins": int(win.sum()),
        "conditional": mean(z["conditional"][paid]),
        "actual_conditional": mean(z["net"][paid]),
        "expected": mean(z["expected"][valid]),
        "actual": mean(z["net"][valid]),
    }
    for field, ix, label in (
        ("fill", valid, z["fill"][valid]),
        ("hit", paid, hit),
        ("win", paid, win),
    ):
        p = z["p_" + field][ix]
        out["p_" + field] = mean(p)
        out[field] = mean(label)
        out[field + "_brier"] = mean((p - label) ** 2)
        out["prior_" + field + "_brier"] = mean((z["prior_" + field][ix] - label) ** 2)
    return out


def quality(books, cuts, z, stop):
    common = np.logical_and.reduce(
        [np.isfinite(z[prefix(k) + "expected"]) for k in METHODS]
    )
    metrics = {
        "slices": len(cuts),
        "assets": len(np.unique(z["asset"])),
        "accounts": {k: performance(b, z) for k, b in books.items()},
    }
    for method in METHODS:
        q = {**z, **{k: z[prefix(method) + k] for k in (*COLUMNS, "rank", "all_rank")}}
        masks = {
            "all": z["tick"] < stop,
            "common": common,
            "selected": q["rank"] > 0,
            "leaders": q["all_rank"] == 1,
        }
        metrics[method] = {k: samples(q, v, stop) for k, v in masks.items()}
    return metrics


def export(dest: Path, src: Path, pin: str, pins: dict, series: str, books, cuts):
    _, start, stop = calendar(series)
    out = _root(dest.parent, dest.name)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use fresh results folder")
    out.mkdir(parents=True, exist_ok=True)
    accounts = {n: b.summary() for n, b in books.items()}
    for k, digest in {**pins, "record.json": pin}.items():
        with _file(_root(src, k)).open("rb") as f, (out / k).open("xb") as g:
            shutil.copyfileobj(f, g)
        require(file_hash(out / k) == digest, "changed forecasts")
    sources = json.loads(_read(out / "sources.json", 10000), object_pairs_hook=_object)
    require(sources["series"] == series, "wrong sources")
    for label in LEDGERS:
        rows = []
        for name, book in books.items():
            seq = book.inventory() if label == "inventory" else getattr(book, label)
            rows.extend({"policy": name, **r} for r in seq)
        write_rows(out / (label + ".csv"), rows, None if rows else ("policy",))
    write_rows(out / "cuts.csv", cuts)
    safe_npz(out / "equity.npz", **{n: np.asarray(b.curve) for n, b in books.items()})
    data = unpack(out / "forecasts.npz")
    doc = {
        "venue": "OKX spot",
        "first": stamp(start),
        "stop": stamp(stop),
        "start": AMOUNT,
        "series": series,
        "pairs": len(books["main"].names),
        "primary": "main",
        "accounts": accounts,
        "receipt_sha256": sources["receipt_sha256"],
        "quality": quality(books, cuts, data, stop),
        "sha256": {k: file_hash(out / k) for k in sorted(TABLES)},
    }
    _save(out / "summary.json", doc)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=("D", "T"))
    p.add_argument("history", type=Path)
    p.add_argument("scores", type=Path)
    p.add_argument("record")
    p.add_argument("output", type=Path)
    a = p.parse_args()
    _, start, stop = calendar(a.series)
    plan, pins = load_plan(a.scores, a.series, a.record)
    books, cuts = replay(
        start,
        stop,
        panels(a.history, a.series),
        plan,
        tuple(active()),
        progress=lambda t: print(a.series, stamp(t), flush=True),
    )
    del plan
    doc = export(a.output, a.scores, a.record, pins, a.series, books, cuts)
    for k, b in doc["accounts"].items():
        print(k, b["orders"], b["bought"], b["final"], b["hit"], b["best"], flush=True)


if __name__ == "__main__":
    main()

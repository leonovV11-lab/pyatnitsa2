"""OKX V30 buy-on-return versus immediate decisions. Historical data only."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root
from research_launch_day_study import write_rows
from research_launch_holdout_data import _file
from research_launch_impulse_features import scan
from research_launch_impulse_study import CUTS, RECENT, days_recent
from research_launch_okx_source import active
from research_launch_reclaim_watch import DECISIONS, WATCHES, Watch
from research_launch_response_panel import TEST_STOP, holdout
from research_launch_response_target import HORIZON, single
from research_launch_universe_book import Book
from research_launch_universe_cash import RECLAIM
from research_launch_universe_data import ACTIVE, read_json, read_seal
from research_launch_universe_features import DAY, HOUR, LOOKBACK, START, STOP, tiles
from research_launch_universe_study import export

EXTRAS = ("cuts.csv", "decisions.csv", "watches.csv", "isolated.csv")


def chunks(stream):
    for tile in stream:
        n = tile.stop - tile.start
        yield tile.start, n, tile.raw[LOOKBACK - DAY :]
        del tile


def step(t, x, decisions, idx, books):
    for q in decisions:
        i = idx[q["symbol"]]
        for k, b in books.items():
            if (k == "immediate") == (q["kind"] == "immediate"):
                b.request(t, i, q["reference"], q["hour"])
    for b in books.values():
        b.advance(t, x)


def observe(stop, t, x, idx, decisions):
    # Computed only after this block's portfolio decisions have finished.
    outcomes = []
    for d in decisions:
        j = d["tick"] - t + DAY
        if d["tick"] + HORIZON > stop:
            z = {
                "reason": "censored",
                "fill": -1,
                "spent": None,
                "proceeds": None,
                "net": None,
                "final": 0,
            }
        else:
            i = idx[d["symbol"]]
            z = single(
                d["tick"], d["reference"], d["hour"], x[j : j + HORIZON, i], True
            )
        outcomes.append({**d, **z})
    return outcomes


def describe(rows):
    rows = list(rows)
    settled = [r for r in rows if r["fill"] >= 0]
    paid = [r for r in settled if r["fill"] == 1]
    return {
        "count": len(rows),
        "known": len(settled),
        "paid": len(paid),
        "won": sum(r["net"] > 0 for r in paid),
        "lost": sum(r["net"] < 0 for r in paid),
        "mean": math.fsum(r["net"] for r in settled) / len(settled)
        if settled
        else None,
    }


def compare(labels):
    old = {(r["origin"], r["symbol"]): r for r in labels if r["kind"] == "immediate"}
    new = {(r["origin"], r["symbol"]): r for r in labels if r["kind"] == "reclaim"}
    require(
        set(new) <= set(old) and len(old) + len(new) == len(labels), "ambiguous origins"
    )
    pairs = sorted(
        key for key in new if new[key]["fill"] >= 0 and old[key]["fill"] >= 0
    )
    return {
        "origin": describe(old.values()),
        "after": describe(new.values()),
        "missed": describe(r for key, r in old.items() if key not in new),
        "paired": {
            "n": len(pairs),
            "before": describe([old[k] for k in pairs]),
            "after": describe([new[k] for k in pairs]),
            "improved": sum(new[k]["net"] > old[k]["net"] for k in pairs),
        },
    }


def decision_stream(out, names, start, stop, stream, books, series, advance, measure):
    """Both experiments get the same observed events before measuring any future exit."""
    monitor = Watch(names)
    last: dict[int, int] = {}
    requests = []
    labels = []
    peak = 0
    clock = start
    tail = None
    with _file(out / "cuts.csv").open("x", encoding="utf-8", newline="") as handle:
        fields: list[str] = list(CUTS) + ["reclaim"]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for t, n, x in stream:
            end = t + n
            require(
                t == clock
                and end <= stop
                and len(x) >= DAY + n + min(HORIZON - 1, stop - end),
                "source calendar gap",
            )
            if tail is not None:
                require(
                    np.array_equal(tail, x[: len(tail)], equal_nan=True),
                    "price discontinuity",
                )
            size = DAY + min(HORIZON - 1, stop - end)
            tail = x[n : n + size].copy()
            started = len(requests)
            for pos, (cut, events) in enumerate(scan(t, names, x, n, last)):
                require(clock == cut["tick"], "clock mismatch")
                j = DAY + pos
                selected = monitor.decide(clock, x[j - HOUR : j], events)
                peak = max(peak, cut["live"])
                cut["reclaim"] = sum(r["kind"] == "reclaim" for r in selected)
                writer.writerow(cut)
                requests.extend(selected)
                advance(clock, x[j], selected, monitor.idx, books)
                clock += 1
            labels.extend(measure(stop, t, x, monitor.idx, requests[started:]))
            print(
                stamp(clock),
                len(monitor.watches),
                len(requests) - len(monitor.watches),
                flush=True,
            )
            del x
    require(clock == stop, "unfinished history")
    monitor.finish()
    write_rows(out / "watches.csv", monitor.watches, WATCHES)
    write_rows(out / "decisions.csv", requests, DECISIONS)
    states = Counter(w["status"] for w in monitor.watches)
    total = len(monitor.watches)
    require(len(requests) == total + states["reclaim"], "inconsistent recovery count")
    quality = {
        "series": series,
        "slices": clock - start,
        "max_simultaneous": peak,
        "immediate": total,
        "reclaim": states["reclaim"],
        "states": dict(states),
    }
    return labels, quality


def simulate(dest: Path, series, names, start, stop, stream, pin, year_hash):
    out = _root(dest.parent, dest.name)
    require(
        (not out.exists() or not any(out.iterdir()))
        and series in ("year", "test", "recent"),
        "fresh result folder required",
    )
    out.mkdir(exist_ok=True, parents=True)
    books = {
        k: Book("reclaim", k, names, start, stop, decimal_thresholds=True)
        for k in RECLAIM
    }
    labels, quality = decision_stream(
        out, names, start, stop, stream, books, series, step, observe
    )
    quality.update(compare(labels))
    write_rows(
        out / "isolated.csv",
        labels,
        (*DECISIONS, "reason", "fill", "spent", "proceeds", "net", "final"),
    )
    if year_hash is not None:
        quality["year_sha256"] = year_hash
    return export(out, "reclaim", pin, books, quality, EXTRAS)


def inputs(series, root, pin, year, year_sha, *, active_only=False):
    if series == "recent":
        names = tuple(sorted(i.symbol for i in active().values()))
        x = days_recent(root, read_json(_root(root, "manifest.json"), pin), names)
        a, b = RECENT
        stream = iter([(a, b - a, x)])
    elif series == "year":
        doc = read_seal(root, pin)
        if active_only:
            require(doc.get("aggregation") == ACTIVE, "traded bars required")
        names = tuple(doc["active"])
        a, b = START, STOP
        stream = chunks(tiles(root, doc, a, b))
    elif series == "test" and year is not None and year_sha:
        previous = read_seal(year, year_sha)
        next_doc = read_seal(root, pin, "next")
        if active_only:
            require(
                previous.get("aggregation") == next_doc.get("aggregation") == ACTIVE,
                "traded panels required",
            )
        names = tuple(sorted(set(previous["active"]).union(next_doc["active"])))
        a, b = STOP, TEST_STOP
        stream = chunks(holdout((year, previous), (root, next_doc), names))
    else:
        raise ValueError("missing series or history")
    require(series == "test" or (year is None and year_sha is None), "extra history")
    return names, a, b, stream


def run(series, root, pin, output, year, year_sha):
    names, a, b, stream = inputs(series, root, pin, year, year_sha)
    return simulate(output, series, names, a, b, stream, pin, year_sha)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=("year", "test", "recent"))
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("output", type=Path)
    p.add_argument("--year", type=Path)
    p.add_argument("--year-sha")
    doc = run(**vars(p.parse_args()))
    for k, v in doc["accounts"].items():
        print(k, v["bought"], v["won"], v["hit"], v["final"], v["worst"])


if __name__ == "__main__":
    main()

"""Offline V27 on two predetermined OKX calendars. No order submission.

Usage: python research_launch_impulse_study.py {impulse,recent} data pin dest
All clocks are 5-minute opens. The end of the last interval is exclusive.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root
from research_launch_day_source import origin
from research_launch_day_study import file_hash, write_rows
from research_launch_flow_verify import unpack
from research_launch_holdout_data import _file
from research_launch_impulse_features import (
    EVENT_FIELDS,
    LIFE,
    OUTCOME_FIELDS,
    apply,
    outcome,
    scan,
)
from research_launch_okx_source import PIN, active
from research_launch_universe_book import Book
from research_launch_universe_cash import EVENT
from research_launch_universe_data import read_json, read_seal, valid
from research_launch_universe_features import DAY, LOOKBACK, START, STOP, tiles
from research_launch_universe_study import export, turnover

RECENT = (origin("2026-12-22"), origin("2026-12-31") + 138)
CUTS = (
    "tick",
    "full",
    "active",
    "live",
    "surge",
    "rising",
    "breakout",
    "upper",
    "eligible",
    "alerts",
)


def days_recent(root: Path, doc, names):
    start, stop = RECENT
    stamps = range(start - DAY, stop, DAY)
    days = {"daily/" + stamp(t)[:10] + ".npz": min(stop - t, DAY) for t in stamps}
    require(
        doc["first_tick"] == start - DAY
        and doc["stop_tick"] == stop
        and doc["right_exclusive"] is True
        and tuple(doc["names"]) == names
        and doc["instruments_sha256"] == PIN
        and set(days) == set(doc["sha256"]),
        "recent market mismatch",
    )
    x = np.full((DAY + stop - start, len(names), 6), np.nan)
    j = 0
    for name, n in days.items():
        file = _file(_root(root, name))
        require(
            0 < file.stat().st_size <= 32_000_000
            and file_hash(file) == doc["sha256"][name],
            "unsealed recent day",
        )
        z = unpack(file)
        require(
            set(z) == {"names", "bars"}
            and z["names"].dtype.kind == "U"
            and z["names"].tolist() == list(names)
            and z["bars"].shape == (n, len(names), 6)
            and z["bars"].dtype == np.float64,
            "unexpected recent tensor",
        )
        x[j : j + n] = z["bars"]
        # Full-day validator also covers the final partial day with NaN padding.
        if n == DAY:
            valid(names, z["bars"])
        else:
            pad = np.full((DAY, len(names), 6), np.nan)
            pad[:n] = z["bars"]
            valid(names, pad)
        j += n
    require(j == len(x), "recent clock gap")
    x.flags.writeable = False
    return x


@dataclass(frozen=True, slots=True)
class Chunk:
    start: int
    n: int
    raw: np.ndarray


def year(root: Path, doc):
    for tile in tiles(root, doc, START, STOP):
        n = tile.stop - tile.start
        extra = min(STOP - tile.stop, LIFE - 1)
        yield Chunk(tile.start, n, tile.raw[LOOKBACK - DAY : LOOKBACK + n + extra])
        del tile


def sink(stack: ExitStack, out: Path, name: str, fields: tuple[str, ...]):
    handle = stack.enter_context(
        _file(out / name).open("x", encoding="utf-8", newline="")
    )
    w = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    return w


def evaluate(part: Chunk, pending, writer, counts):
    # All choices and capital allocations in this block are complete. These
    # labels are diagnostic only and are never fed back into either selector.
    for event, i in pending:
        t = event["tick"]
        j = t - part.start + DAY
        stats = outcome(event["reference"], part.raw[j : j + LIFE, i])
        writer.writerow({"tick": t, "symbol": event["symbol"], **stats})
        if event["decision"] != "alert":
            continue
        counts["first_" + stats["first"]] += 1
        for key in ("one_hour", "six_hours"):
            if stats[key] is not None:
                counts[key + "_known"] += 1
                counts[key + "_up"] += int(stats[key] > 0)
                counts[key + "_five"] += int(stats[key] >= 0.05)


def simulate(
    study: str,
    pin: str,
    names: tuple[str, ...],
    start: int,
    stop: int,
    segments,
    dest: Path,
    source=None,
):
    require(study in ("impulse", "recent"), "unknown calendar")
    out = _root(dest.parent, dest.name)
    require(not out.exists() or not any(out.iterdir()), "use fresh output")
    out.mkdir(exist_ok=True, parents=True)
    books = {k: Book(study, k, names, start, stop) for k in EVENT}
    idx = {name: i for i, name in enumerate(names)}
    last: dict[int, int] = {}
    counts: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    peak = 0
    clock = start
    files = ["cuts.csv", "events.csv", "outcomes.csv"]
    with ExitStack() as stack:
        cuts = sink(stack, out, files[0], CUTS)
        signals = sink(stack, out, files[1], EVENT_FIELDS)
        labels = sink(stack, out, files[2], OUTCOME_FIELDS)
        previous = None
        for part in segments:
            x = part.raw
            end = clock + part.n
            require(
                part.start == clock
                and part.n > 0
                and end <= stop
                and len(x) >= DAY + part.n + min(stop - end, LIFE - 1),
                "clock or label gap",
            )
            if previous is not None:
                require(
                    np.array_equal(previous, x[: len(previous)], equal_nan=True),
                    "inconsistent overlap",
                )
            previous = x[part.n : part.n + DAY + min(stop - end, LIFE - 1)].copy()
            pending = []
            for j, (cut, events) in enumerate(scan(part.start, names, x, part.n, last)):
                require(cut["tick"] == clock, "decision clock gap")
                cuts.writerow(cut)
                peak = max(peak, cut["live"])
                for k in CUTS[1:]:
                    counts[k] += cut[k]
                counts["slices"] += 1
                signals.writerows(events)
                for event in events:
                    pending.append((event, idx[event["symbol"]]))
                    if event["decision"] == "alert":
                        counts["old_pass"] += event["old_ok"]
                apply(clock, events, idx, books)
                for b in books.values():
                    b.advance(clock, x[DAY + j])
                clock += 1
            evaluate(part, pending, labels, outcomes)
            print(
                stamp(clock),
                counts["upper"],
                counts["alerts"],
                len(books["early"].orders),
                flush=True,
            )
            del part, x
    require(clock == stop and counts["slices"] == stop - start, "incomplete experiment")
    quality = {
        **counts,
        "max_simultaneous": peak,
        "cooldown": counts["upper"] - counts["eligible"],
        "ranked_out": counts["eligible"] - counts["alerts"],
        "outcomes": dict(outcomes),
    }
    if source is not None:
        totals, bound = turnover(*source)
        write_rows(out / "turnover.csv", totals)
        files.append("turnover.csv")
        quality["capacity"] = bound
    return export(out, study, pin, books, quality, files)


def run(study: str, root: Path, pin: str, dest: Path):
    if study == "impulse":
        doc = read_seal(root, pin)
        return simulate(
            study,
            pin,
            tuple(doc["active"]),
            START,
            STOP,
            year(root, doc),
            dest,
            (root, doc),
        )
    if study != "recent":
        raise ValueError("unknown study")
    info = read_json(_root(root, "manifest.json"), pin)
    names = tuple(sorted(i.symbol for i in active().values()))
    require(len(names) == 286, "different instrument list")
    start, stop = RECENT
    x = days_recent(root, info, names)
    return simulate(
        study, pin, names, start, stop, (Chunk(start, stop - start, x),), dest
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("impulse", "recent"))
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("dest", type=Path)
    doc = run(**vars(parser.parse_args()))
    for k, a in doc["accounts"].items():
        print(k, a["orders"], a["bought"], a["final"], a["hit"], a["worst"])


if __name__ == "__main__":
    main()

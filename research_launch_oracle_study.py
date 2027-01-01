"""V36. Offline proof search with access to future data. Never generates signals."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash
from research_launch_holdout_data import _file
from research_launch_lag_features import FIELDS, KINDS
from research_launch_lag_source import DATES, SOURCES, inputs
from research_launch_oracle_bound import GOAL, INITIAL, certify
from research_launch_oracle_market import MODES, build
from research_launch_oracle_path import example
from research_launch_universe_data import read_json
from research_launch_universe_features import DAY, HOUR

CSV = {
    "days": ("date", "mode", "status", "paths", "profit", "upper", "entries"),
    "paths": (
        "date",
        "mode",
        "t",
        "s",
        "symbol",
        "gross_steps",
        "steps",
        "spent",
        "proceeds",
        "pnl",
    ),
    "weights": ("date", "mode", *(f"f{j}" for j in range(DAY + 1))),
    "sales": ("date", "mode", "s", "symbol", "z"),
}
MARGIN = 1e-7


def alerts(path, seal, series, names, start, stop, pins):
    doc = read_json(_root(path, "summary.json"), seal)
    require(
        doc["study"] == "lag"
        and doc["primary"] == "lag"
        and doc["quality"]["series"] == series
        and doc["first_tick"] == start
        and doc["stop_tick"] == stop
        and doc["pairs"] == len(names)
        and doc["previous_sha256"] == pins,
        "wrong lag experiment",
    )
    source = _file(_root(path, "decisions.csv"))
    require(file_hash(source) == doc["sha256"]["decisions.csv"], "unsealed alerts")
    ids = {s: i for i, s in enumerate(names)}
    schedule = defaultdict(list)
    counts: dict[str, int] = dict.fromkeys(KINDS, 0)
    previous = start
    with source.open(encoding="utf-8", newline="") as h:
        rows = csv.DictReader(h)
        require(tuple(rows.fieldnames or ()) == FIELDS, "wrong alerts")
        for r in rows:
            tick = int(r["tick"])
            key = r["kind"]
            j = (tick - start) % DAY
            require(
                key in KINDS
                and previous <= tick < stop
                and j <= 22 * HOUR
                and r["symbol"] in ids,
                "wrong alert clock or symbol",
            )
            previous = tick
            counts[key] += 1
            if key == "lag":
                schedule[tick - j].append((j, ids[r["symbol"]]))
    require(counts == doc["quality"]["decisions"], "incomplete decisions")
    return schedule


def classify(gain, upper):
    require(math.isfinite(gain) and gain >= 0, "invalid lower witness")
    if upper is None:
        require(gain > GOAL - INITIAL + MARGIN, "no strict witness")
        return "possible"
    require(math.isfinite(upper) and upper >= INITIAL + gain, "incompatible bounds")
    return "excluded" if upper < GOAL else "unknown"


def prove(w, names, x, m, day, mode):
    result = example(m, x, mode)
    gain = math.fsum(r["pnl"] for r in result)
    upper = None
    for r in result:
        i = r["index"]
        require(m.buys(mode)[r["t"], i] > 0, "unavailable purchase")
        w["paths"].writerow(
            (
                day,
                mode,
                r["t"],
                r["s"],
                names[i],
                r["gross_steps"],
                r["steps"],
                r["spent"],
                r["proceeds"],
                r["pnl"],
            )
        )
    if gain <= GOAL - INITIAL + MARGIN:
        upper, f, z = certify(m, mode)
        w["weights"].writerow((day, mode, *f.tolist()))
        for s, i in zip(*np.nonzero(z), strict=True):
            w["sales"].writerow((day, mode, s, names[i], float(z[s, i])))
    status = classify(gain, upper)
    entries = int(np.count_nonzero(m.buys(mode)))
    w["days"].writerow((day, mode, status, len(result), gain, upper, entries))
    return status


def simulate(path, series, names, start, stop, stream, schedule, pins, seal):
    out = _root(path.parent, path.name)
    require(
        series in DATES
        and start < stop
        and (stop - start) % DAY == 0
        and (not out.exists() or not any(out.iterdir())),
        "new output required",
    )
    out.mkdir(parents=True, exist_ok=True)
    stats = {
        mode: dict.fromkeys(("possible", "excluded", "unknown"), 0) for mode in MODES
    }
    clock = start
    tail = None
    with ExitStack() as stack:
        writers = {}
        for label, head in CSV.items():
            f = stack.enter_context(
                _file(out / (label + ".csv")).open("x", encoding="utf-8", newline="")
            )
            w = csv.writer(f, lineterminator="\n")
            w.writerow(head)
            writers[label] = w
        for t, x in stream:
            require(
                t == clock and t < stop and x.shape == (2 * DAY, len(names), 6),
                "partial day or calendar gap",
            )
            if tail is not None:
                require(
                    np.array_equal(tail, x[:DAY], equal_nan=True), "discontinuous tape"
                )
            tail = x[DAY:].copy()
            day = stamp(t)[:10]
            m = build(x, schedule.get(t, ()))
            for mode in MODES:
                stats[mode][prove(writers, names, x, m, day, mode)] += 1
            clock += DAY
            if (clock - start) // DAY % 25 == 0 or clock == stop:
                print(day, stats, flush=True)
            del m
        require(clock == stop, "unfinished market")
    result = {
        "study": "oracle",
        "series": series,
        "lag_sha256": seal,
        "previous_sha256": pins,
        "first_tick": start,
        "stop_tick": stop,
        "first": stamp(start),
        "stop": stamp(stop),
        "pairs": len(names),
        "days": (stop - start) // DAY,
        "start": INITIAL,
        "target": GOAL,
        "counts": stats,
        "sha256": {n + ".csv": file_hash(out / (n + ".csv")) for n in CSV},
    }
    _save(out / "summary.json", result)
    return result


def run(series, sources, lag, seal, out):
    names, start, stop, stream = inputs(series, sources)
    pins = {s: a[1] for s, a in sources.items()}
    picks = alerts(lag, seal, series, names, start, stop, pins)
    return simulate(out, series, names, start, stop, stream, picks, pins, seal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=DATES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lag", nargs=2, required=True, metavar=("FOLDER", "SHA256"))
    for k in SOURCES:
        parser.add_argument("--" + k, nargs=2, metavar=("FOLDER", "SHA256"))
    args = parser.parse_args()
    sources = {}
    for k in SOURCES:
        parts = getattr(args, k)
        if parts:
            sources[k] = (Path(parts[0]), parts[1])
    run(args.series, sources, Path(args.lag[0]), args.lag[1], args.output)
    print(file_hash(args.output / "summary.json"))


if __name__ == "__main__":
    main()

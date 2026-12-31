"""Fixed-start independent day diagnostic for the previously saved V26/V27. Offline."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash, write_rows
from research_launch_diagnostic_cases import LEVELS, isolated, moves, week_ci
from research_launch_holdout_data import _file
from research_launch_universe_book import Book, metrics
from research_launch_universe_cash import EVENT
from research_launch_universe_data import read_json, read_seal
from research_launch_universe_features import DAY, HOUR, LOOKBACK, START, STOP, tiles
from research_launch_universe_fit import admit

POLICIES = ("gate", "raw", *EVENT)
TABLES = ("days", "deals", "orders", "fills")


def verify(path: Path, pin: str, source: str, study: str, files):
    obj = read_json(_root(path, "summary.json"), pin)
    require(
        obj["study"] == study
        and obj["first_tick"] == START
        and obj["stop_tick"] == STOP
        and obj["previous_sha256"] == source,
        "wrong year or source",
    )
    for k in files:
        require(file_hash(_file(_root(path, k))) == obj["sha256"][k], "changed table")


def read(p: Path):
    with _file(p).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def inputs(u: Path, v: Path, names, prior):
    verify(u, prior["universe"], prior["data"], "universe", ["leaders.csv"])
    verify(v, prior["impulse"], prior["data"], "impulse", ["events.csv", "fills.csv"])
    idx = {name: i for i, name in enumerate(names)}
    hourly = defaultdict(list)
    shocks = defaultdict(list)
    for e in read(u / "leaders.csv"):
        t = int(e["tick"])
        if t < START:
            continue
        allowed = admit(int(e["group"]), int(e["history"]), float(e["expected"]))
        hourly[t].append(
            (idx[e["symbol"]], float(e["price"]), float(e["hour"]), allowed)
        )
    for e in read(v / "events.csv"):
        if e["decision"] == "alert":
            shocks[int(e["tick"])].append(
                (
                    idx[e["symbol"]],
                    float(e["reference"]),
                    float(e["hour"]),
                    bool(int(e["old_ok"])),
                )
            )
    paid = [
        (int(r["tick"]), idx[r["symbol"]])
        for r in read(v / "fills.csv")
        if r["policy"] == "early" and r["side"] == "buy"
    ]
    return hourly, shocks, paid


def daily(root, doc):
    for tile in tiles(root, doc, START, STOP):
        for t in range(tile.start, tile.stop, DAY):
            j = t - tile.start + LOOKBACK
            yield t, tile.raw[j : j + DAY]
        del tile


def account(books):
    days = [b.days[0] for b in books]
    out = metrics(days)
    changes = [q["fraction"] for q in days]
    out.update(mean=math.fsum(changes) / len(days), interval95=week_ci(changes))
    for k in ("bought", "won", "orders", "closed", "skipped"):
        out[k] = sum(r[k] for r in days)
    out["writeoffs"] = sum(b.zeroed for b in books)
    for k in ("fee", "impact", "dust", "gross"):
        out[k] = math.fsum(r[k] for r in days)
    out["net"] = math.fsum(r["end"] - r["start"] for r in days)
    require(
        abs(out["gross"] - out["impact"] - out["fee"] - out["dust"] - out["net"])
        < 1e-6,
        "daily cash mismatch",
    )
    return out


def session(start, names, x, hourly, shocks):
    books = {
        k: Book("impulse" if k in EVENT else "universe", k, names, start, start + DAY)
        for k in POLICIES
    }
    observations = []
    for j, row in enumerate(x):
        t = start + j
        for i, ref, turn, allowed in hourly.get(t, ()):
            books["raw"].request(t, i, ref, turn)
            if allowed:
                books["gate"].request(t, i, ref, turn)
        for i, ref, turn, old in shocks.get(t, ()):
            for k in EVENT:
                if k != "old" or old:
                    books[k].request(t, i, ref, turn)
            observations.append(
                {
                    "tick": t,
                    "symbol": names[i],
                    **isolated(x[:, i, :], j, ref, turn),
                    "old_ok": int(old),
                }
            )
        for b in books.values():
            b.advance(t, row)
    for b in books.values():
        b.summary()
    return books, observations


def group_times(pairs):
    """Index the first event on a UTC day. Times are close boundaries."""
    by_day: dict[int, dict[int, int]] = defaultdict(dict)
    for tick, i in pairs:
        record = by_day[tick // DAY * DAY]
        if i not in record or tick < record[i]:
            record[i] = tick
    return by_day


def describe(rows, level):
    current = [r for r in rows if r["level"] == level]
    return {
        "count": len(current),
        **{k: sum(r[k] != -1 for r in current) for k in ("alert", "year", "reset")},
    }


def detail(rows):
    bought = [r for r in rows if r["status"] == "bought"]
    return {
        "alerts": len(rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "bought": len(bought),
        "won": sum(r["pnl"] > 0 for r in bought),
        "net": math.fsum(r["pnl"] for r in rows),
        "spent": math.fsum(r["spent"] for r in rows),
    }


def simulate(dest: Path, names, stream, hourly, shocks, paid, prior, start, stop):
    out = _root(dest.parent, dest.name)
    require(
        (not out.exists() or not any(out.iterdir()))
        and (start + 3 * HOUR) % DAY == 0
        and (stop - start) % DAY == 0,
        "fresh output and MSK calendar required",
    )
    out.mkdir(exist_ok=True, parents=True)
    idx = {name: i for i, name in enumerate(names)}
    all_books = {k: [] for k in POLICIES}
    upper = []
    separate = []
    jumps = []
    alert_times = group_times(
        (t, i) for t, signals in shocks.items() for i, *_ in signals
    )
    money = group_times(paid)
    previous = None
    last = []
    pivot = 3 * HOUR
    clock = start
    for t, x in stream:
        require(
            t == clock and t < stop and x.shape == (DAY, len(names), 6), "wrong day"
        )
        b, cases = session(t, names, x, hourly, shocks)
        for k, book in b.items():
            all_books[k].append(book)
        separate.extend(cases)
        cap = math.fsum(r["upper"] for r in cases)
        require(cap + 1e-7 >= b["early"].curve[-1] - 1000, "profit exceeded ceiling")
        upper.append({"date": stamp(t)[:10], "upper": cap, "excluded": int(cap < 50)})
        paid_today = [
            (r["tick"], idx[r["symbol"]])
            for r in b["early"].fills
            if r["side"] == "buy"
        ]
        if previous is not None:
            utc = t + pivot - DAY
            whole = np.concatenate((previous, x[:pivot]), axis=0)
            reset = group_times(last + paid_today)
            jumps.extend(
                moves(utc, names, whole, (alert_times[utc], money[utc], reset[utc]))
            )
        last = paid_today
        previous = x[pivot:].copy()
        clock += DAY
        if len(upper) % 30 == 0:
            print("days", len(upper), "isolated", len(separate), flush=True)
        del x
    require(clock == stop, "missing sessions")
    files = []
    for k in TABLES:
        values = [
            {"date": b.days[0]["date"], "policy": name, **r}
            for name, books in all_books.items()
            for b in books
            for r in getattr(b, k)
        ]
        name = k + ".csv"
        write_rows(out / name, values, None if values else ("date", "policy"))
        files.append(name)
    for name, values in (
        ("isolated.csv", separate),
        ("moves.csv", jumps),
        ("ceiling.csv", upper),
    ):
        write_rows(out / name, values, None if values else ("tick", "symbol"))
        files.append(name)
    doc = {
        "study": "independent_days",
        "first_tick": start,
        "stop_tick": stop,
        "previous_sha256": prior,
        "days": len(upper),
        "utc_days": len(upper) - 1,
        "excluded": sum(r["excluded"] for r in upper),
        "accounts": {k: account(v) for k, v in all_books.items()},
        "moves": {str(level): describe(jumps, level) for level in LEVELS},
        "isolated": {
            "all": detail(separate),
            "old": detail([r for r in separate if r["old_ok"]]),
            "new": detail([r for r in separate if not r["old_ok"]]),
        },
        "sha256": {k: file_hash(out / k) for k in sorted(files)},
    }
    _save(out / "summary.json", doc)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "universe", "impulse"):
        parser.add_argument(k, type=Path)
        parser.add_argument(k + "_sha")
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    prior = {"data": a.data_sha, "universe": a.universe_sha, "impulse": a.impulse_sha}
    doc = read_seal(a.data, prior["data"])
    names = tuple(doc["active"])
    h, s, p = inputs(a.universe, a.impulse, names, prior)
    result = simulate(a.output, names, daily(a.data, doc), h, s, p, prior, START, STOP)
    for k, r in result["accounts"].items():
        print(k, r["orders"], r["bought"], r["hit"], r["mean"], r["best"])
    print("excluded", result["excluded"], "moves", result["moves"])


if __name__ == "__main__":
    main()

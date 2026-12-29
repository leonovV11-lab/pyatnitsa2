"""Post-hoc sensitivity to a missed winner. Never used to select a live trade.

Re-evaluate the original signal list on 5-minute data. A cancelled idea
does not promote another name. Its cash is available at the next decision.
"""

from __future__ import annotations

import argparse
import csv
import math
from itertools import groupby
from pathlib import Path

import numpy as np

import research_launch_data as raw
from research_launch_carry_book import Book
from research_launch_carry_market import SAMPLES, history
from research_launch_carry_rank import HOURS, History
from research_launch_carry_study import account
from research_launch_day_input import _root, _save
from research_launch_day_study import file_hash, write_rows
from research_launch_holdout_data import _file


class Omit(Book):
    def __init__(self, start: int, pair: str, signal: int | None):
        super().__init__("carry", start)
        self.pair = pair
        self.signal = signal
        self.removed = 0

    def _plan(self, r, last):
        planned, original = super()._plan(r, last)
        if self.signal is not None and self.signal != r.tick:
            return planned, original
        keep = [(i, b) for i, b in original if r.names[i] != self.pair]
        self.removed += len(original) - len(keep)
        return planned, keep


def dependence(rows):
    r = np.array([float(z["fraction"]) for z in rows])
    if not len(r) or not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError("invalid days")
    ordered = np.sort(r)
    segments = [(hit, len(list(days))) for hit, days in groupby(r >= 0.05)]
    blocks = [float(np.prod(1 + r[i : i + 7]) - 1) for i in range(0, len(r) - 6, 7)]
    return {
        "total": float(np.prod(1 + r) - 1),
        "longest_hit_run": max((n for hit, n in segments if hit), default=0),
        "longest_miss_run": max((n for hit, n in segments if not hit), default=0),
        "without_best_day": float(np.prod(1 + ordered[:-1]) - 1),
        "without_worst_day": float(np.prod(1 + ordered[1:]) - 1),
        "median": float(np.median(r)),
        "worst_5pct_mean": float(
            ordered[: max(1, math.ceil(len(ordered) * 0.05))].mean()
        ),
        "full_seven_day_blocks": len(blocks),
        "seven_day_hits": sum(ret >= 0.05 for ret in blocks),
    }


def drivers(deals):
    won = [x for x in deals if float(x["pnl"]) > 0]
    if not won:
        return None
    return max(won, key=lambda x: float(x["pnl"]))


def rerun(
    key: str, cache: Path, base: Path, dest: Path, recent: Path | None, *, online=False
):
    span = SAMPLES[key]
    folder = _root(base, key)
    out = _root(dest, key)
    if out.exists() and any(out.iterdir()):
        raise ValueError("fresh output required")
    info = raw._read_json(_file(folder / "summary.json"))
    for f in ("orders.csv", "deals.csv", "days.csv", "sources.json"):
        if file_hash(folder / f) != info["sha256"][f]:
            raise ValueError("changed input journal")

    def rows(f):
        with (folder / f).open(encoding="utf8", newline="") as reader:
            return [r for r in csv.DictReader(reader) if r["policy"] == "carry"]

    deals = rows("deals.csv")
    selected = drivers(deals)
    src = raw._read_json(_file(folder / "sources.json"))
    ledger = {}
    original = Book("carry", span.start)
    alternatives = {}
    report = {
        "series": key,
        "digest": file_hash(folder / "summary.json"),
        "calendar": dependence(rows("days.csv")),
        "best": selected,
    }
    if selected is not None:
        signal = next(x for x in rows("orders.csv") if x["order"] == selected["order"])
        symbol = selected["symbol"]
        alternatives["skip_entry"] = Omit(span.start, symbol, int(signal["tick"]))
        alternatives["skip_symbol"] = Omit(span.start, symbol, None)
    names, bars = history(key, cache, recent, ledger, online=online)
    state = History(names)
    for t, frame in bars:
        if t >= span.start:
            r = state.snapshot(t)
            for b in (original, *alternatives.values()):
                b.step(r, frame, last=t + HOURS == span.stop)
        state.observe(t, frame)
    if ledger != src or account(original) != info["accounts"]["carry"]:
        raise ArithmeticError("unmodified historical book not reproduced")
    for key_name, b in alternatives.items():
        if b.removed == 0 or (key_name == "skip_entry" and b.removed != 1):
            raise ArithmeticError("missed-entry schedule not applied")
        if key_name == "skip_symbol" and any(d["symbol"] == b.pair for d in b.deals):
            raise ArithmeticError("forbidden entry applied")
        report[key_name] = {"omitted": b.removed, "account": account(b)}
    out.mkdir(exist_ok=True, parents=True)
    for name, b in alternatives.items():
        write_rows(out / (name + ".csv"), b.days)
    _save(out / "comparison.json", report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("series", choices=tuple(SAMPLES))
    cli.add_argument("cache", type=Path)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--recent", type=Path)
    cli.add_argument("--online", action="store_true")
    a = cli.parse_args()
    result = rerun(a.series, a.cache, a.results, a.output, a.recent, online=a.online)
    print(result["calendar"])
    for scenario in ("skip_entry", "skip_symbol"):
        if scenario in result:
            s = result[scenario]["account"]
            print(scenario, s["final"], s["hit"], s["drawdown"])


if __name__ == "__main__":
    main()

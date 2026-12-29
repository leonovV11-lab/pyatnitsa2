"""Offline integrity checks and per-date CSV exports of historical V19 scores.

python research_launch_carry_report.py RESULTS --series D
python research_launch_carry_report.py RESULTS --series D --date 2026-12-01 --csv DAY.csv

The first command checks a run but writes nothing. File hashes detect changes
relative to a trusted summary, not substitution of the whole run. Price labels
are checked independently where the same asset is also eligible 24 h later.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research_launch_carry_market import SAMPLES
from research_launch_carry_rank import HOURS
from research_launch_data import _read_json
from research_launch_day_book import stamp
from research_launch_day_input import _root
from research_launch_day_source import DAY, origin
from research_launch_day_study import file_hash, write_rows
from research_launch_holdout_data import _file
from research_launch_panel import read_npz

TABLES = (
    "days.csv",
    "deals.csv",
    "orders.csv",
    "fills.csv",
    "hours.csv",
    "sources.json",
    "forecasts.npz",
    "equity.npz",
)
VALUES = (
    "price",
    "week",
    "month",
    "vol",
    "hour",
    "day",
    "score",
    "rank",
    "included",
    "clean_rank",
    "liquid_rank",
)
FIELDS = ("tick", "asset", "names", *VALUES, "ret24")
COLUMNS = ("msk", "symbol", *VALUES, "condition", "ret24")


def checked(folder: Path, name: str, pins: dict) -> Path:
    if name not in TABLES or name not in pins:
        raise ValueError("unknown result table")
    path = _file(_root(folder, name))
    if file_hash(path) != pins[name]:
        raise ValueError("result hash mismatch for " + name)
    return path


def selection(x, start: int, stop: int, final: int):
    """Show raw 24h returns only where observed, never fill gaps with zero."""
    left, right = np.searchsorted(x["tick"], [start, stop])
    for j in range(left, right):
        t = int(x["tick"][j])
        censored = t + DAY > final
        y = float(x["ret24"][j])
        known = bool(np.isfinite(y))
        if np.isinf(y) or (known and censored):
            raise ValueError("invalid future return")
        yield {
            "msk": stamp(t),
            "symbol": str(x["names"][x["asset"][j]]),
            **{k: x[k][j].item() for k in VALUES if k in x},
            "condition": "censored"
            if censored
            else ("observed" if known else "missing"),
            "ret24": y if known else "",
        }


def validate(x, start: int, stop: int) -> int:
    names, ids = x["names"], x["asset"]
    tick, price, y = x["tick"], x["price"], x["ret24"]
    n = len(names)
    if (
        names.ndim != 1
        or not 0 < n <= 10000
        or names.dtype.kind != "U"
        or tuple(sorted(set(names))) != tuple(names)
        or any(not s.endswith("USDT") or not s.isalnum() for s in names)
        or any(v.shape != (len(tick),) for k, v in x.items() if k != "names")
        or any(v.dtype.kind != "i" for v in (tick, ids))
        or any(v.dtype.kind != "f" for v in (y, price))
        or stop <= start
        or np.any((tick < start) | (tick >= stop) | ((tick - start) % HOURS != 0))
        or np.any((ids < 0) | (ids >= n))
        or not np.all(np.isfinite(price) & (price > 0))
        or np.isinf(y).any()
        or (y <= -1).any()
        or np.any(np.isfinite(y) & (tick.astype(np.int64) + DAY > stop))
    ):
        raise ValueError("invalid score universe, price or clock")
    # The NPZ has a sparse panel. A later price can exist even when that
    # instrument no longer satisfies the filters. Only compare exact pairs.
    keys = tick.astype(np.int64) * n + ids
    if np.any(np.diff(keys) <= 0):
        raise ValueError("duplicate or unordered predictions")
    targets = keys + DAY * n
    following = np.searchsorted(keys, targets)
    src = np.flatnonzero(following < len(keys))
    src = src[keys[following[src]] == targets[src]]
    if not np.array_equal(price[following[src]] / price[src] - 1, y[src]):
        raise ValueError("future return differs from matched eligible quote")
    return len(src)


def report(folder: Path, series: str, day: str | None = None, dest: Path | None = None):
    span = SAMPLES[series]
    if (day is None) != (dest is None):
        raise ValueError("use both --date and --csv to export")
    begin = span.start
    if day is not None:
        begin = origin(date.fromisoformat(day).isoformat())
        if not span.start <= begin < span.stop:
            raise ValueError("date outside chosen series")
    src = _root(folder, series)
    doc = _read_json(_file(src / "summary.json"))
    if (
        doc["first"] != stamp(span.start)
        or doc["stop"] != stamp(span.stop)
        or set(doc["sha256"]) != set(TABLES)
    ):
        raise ValueError("wrong summary or result set")
    paths = {k: checked(src, k, doc["sha256"]) for k in TABLES}
    p = paths["forecasts.npz"]
    with ZipFile(p) as z:
        if (
            set(z.namelist()) != {k + ".npy" for k in FIELDS}
            or len(z.filelist) != len(FIELDS)
            or sum(m.file_size for m in z.filelist) > 200_000_000
        ):
            raise ValueError("invalid score archive")
    x = read_npz(p)
    matched = validate(x, span.start, span.stop)
    y = x["ret24"]
    actual = {
        "forecasts": len(y),
        "labels": int(np.isfinite(y).sum()),
        "censored": int((x["tick"] + DAY > span.stop).sum()),
    }
    actual["missing_close"] = len(y) - actual["labels"] - actual["censored"]
    if any(doc["quality"][k] != v for k, v in actual.items()):
        raise ValueError("forecast count mismatch")
    if dest is not None:
        if dest.suffix.lower() != ".csv":
            raise ValueError("CSV output required")
        rows = list(selection(x, begin, begin + DAY, span.stop))
        write_rows(_root(dest.parent, dest.name), rows, COLUMNS)
        actual["exported"] = len(rows)
    return {**actual, "matched_24h": matched}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--series", required=True, choices=tuple(SAMPLES))
    p.add_argument("--date")
    p.add_argument("--csv", type=Path)
    a = p.parse_args()
    print(a.series, report(a.folder, a.series, a.date, a.csv))


if __name__ == "__main__":
    main()

"""Independent V16 control using exported CSVs. Standard library only.

python research_launch_check_selection.py ROOT
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import date, datetime, timedelta
from itertools import groupby
from math import fsum, isclose, isfinite
from pathlib import Path

WEEK = timedelta(days=7)


def same(a, b):
    x, y = float(a), float(b)
    if not (isfinite(x) and isfinite(y) and isclose(x, y, rel_tol=1e-11, abs_tol=1e-9)):
        raise ValueError(f"independent audit mismatch: {a} vs {b}")


def monday(stamp):
    x = datetime.fromisoformat(stamp)
    if (
        x.utcoffset() != timedelta(hours=3)
        or x.weekday() >= 5
        or x.hour % 4
        or x.minute
        or x.second
        or x.microsecond
    ):
        raise ValueError("invalid decision timestamp")
    return x.date() - timedelta(days=x.weekday())


def reconstruct(rows):
    seen = set()
    buckets = defaultdict(list)
    for r in rows:
        stamp = r["decision"]
        dt = monday(stamp)
        k = (stamp, r["asset"])
        rank = (stamp, int(r["rank"]))
        if k in seen or rank in seen or rank[1] not in (1, 2):
            raise ValueError("duplicate or non-leader in historical evidence")
        seen.update((k, rank))
        g, l, y = map(float, (r["gain"], r["loss"], r["outcome"]))
        if not (
            g > l >= 0
            and all(map(isfinite, (g, l, y)))
            and r["regime"] in ("up", "down")
            and dt.isoformat() == r["week"]
        ):
            raise ValueError("bad leader evidence")
        buckets[dt].append((r["regime"], g, l, max(0.0, y), max(0.0, -y)))
    return buckets


def inspect_factor(row, buckets):
    dt, start, end = map(date.fromisoformat, (row["week"], row["first"], row["last"]))
    expected = dt - 27 * WEEK
    if dt < date(2024, 1, 1):
        expected = max(expected, date(2022, 10, 31))
    n = int(row["weeks"])
    if (
        dt.weekday()
        or start != expected
        or end != dt - 2 * WEEK
        or not 7 <= n <= 26
        or start + (n - 1) * WEEK != end
    ):
        raise ValueError("calendar mismatch or embargo leak")
    state = row["regime"]
    records = [
        r
        for i in range(n)
        for r in buckets[start + i * WEEK]
        if state == "pooled" or r[0] == state
    ]
    same(row["n"], len(records))
    cash = [fsum(r[i] for r in records) for i in range(1, 5)]
    for k, v in zip(
        ("predicted_gain", "predicted_loss", "actual_gain", "actual_loss"),
        cash,
        strict=True,
    ):
        same(row[k], v)
    g, l, a, b = cash
    valid = g > 0 and l > 0
    pair = (a / g, b / l) if valid else (0.0, 0.0)
    if str(valid) != row["valid"]:
        raise ValueError("invalid denominator flag")
    same(row["gain"], pair[0])
    same(row["loss"], pair[1])
    return pair


def pair(r):
    f, p, g, l = (
        float(r[k]) for k in ("p_fill", "p_win_if_filled", "mean_gain", "mean_loss")
    )
    if not (0 <= f <= 1 and 0 <= p <= 1 and g >= 0 and 0 <= l <= 1):
        raise ValueError("invalid model components")
    same(r["p_positive"], f * p)
    a = f * p * g
    b = f * (1 - p) * l
    same(a - b, r["raw_net"])
    return a, b


def keyed(rows):
    out = {(r["policy"], r["signal"], r["asset"]): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("duplicate key")
    return out


def check(path):
    def rows(name):
        with (path / name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    summary = json.loads((path / "summary.json").read_bytes())
    start = date.fromisoformat(summary["from_msk"])
    end = date.fromisoformat(summary["until_msk"])
    old = rows("calibration.csv")
    buckets = reconstruct(old)
    verify = {
        (r["decision"], r["asset"]): r
        for r in old
        if date.fromisoformat(r["week"]) >= start
    }
    ratios = {}
    for record in rows("factors.csv"):
        key = (date.fromisoformat(record["week"]), record["regime"])
        if key in ratios:
            raise ValueError("duplicate coefficients")
        ratios[key] = inspect_factor(record, buckets)
    cal = {start + i * WEEK for i in range((end - start).days // 7)}
    if set(ratios) != {(d, state) for d in cal for state in ("up", "down", "pooled")}:
        raise ValueError("missing calibration week")
    orders = keyed(rows("orders.csv"))
    trades = keyed(rows("trades.csv"))
    count = 0
    top_count = 0
    signals = 0
    last = None
    with gzip.open(path / "forecasts.csv.gz", "rt", encoding="utf8", newline="") as f:
        for at, group in groupby(csv.DictReader(f), lambda r: r["time_msk"]):
            dt = monday(at)
            if dt not in cal or (last and last >= at):
                raise ValueError("forecast outside calendar")
            last = at
            items = list(group)
            if len({r["asset"] for r in items}) != len(items):
                raise ValueError("duplicate forecast")
            items.sort(
                key=lambda r: (
                    -float(r["model_budget"]) * float(r["raw_net"]),
                    r["asset"],
                )
            )
            for rank, r in enumerate(items, 1):
                count += 1
                same(rank, r["rank"])
                amount = min(0.001 * float(r["hourly_usdt"]), 100.0)
                same(amount, r["model_budget"])
                g, l = pair(r)
                top = rank <= 2 and float(r["raw_net"]) > 0
                same(int(top), r["leader"])
                top_count += int(top)
                median = float(r["median_4h"])
                if not isfinite(median):
                    raise ValueError("missing market")
                state = "up" if median > 0 else "down"
                if top and dt < end - 2 * WEEK:
                    prev = verify.pop((at, r["asset"]))
                    if prev["regime"] != state:
                        raise ValueError("historical state changed")
                    for k, v in (
                        ("rank", rank),
                        ("gain", g * amount),
                        ("loss", l * amount),
                        ("outcome", float(r["net"]) * amount),
                    ):
                        same(prev[k], v)
                for key, prefix in (
                    ("regime", ""),
                    ("pooled", "pooled_"),
                    ("leaders", "leaders_"),
                    ("frequent", "frequent_"),
                ):
                    if key in ("regime", "pooled"):
                        kg, kl = ratios[dt, state if key == "regime" else "pooled"]
                        score = g * kg - l * kl if top else 0.0
                    else:
                        score = float(r["raw_net"]) if key == "frequent" or top else 0.0
                    if not prefix:
                        same(score, r["expected_net"])
                        same(int(float(r["expected_net"]) > 0), r["approved"])
                    else:
                        same(score, r[prefix + "net_estimate"])
                    k = (key, at, r["asset"])
                    order = orders.pop(k, None)
                    trade = trades.pop(k, None)
                    same(int(order is not None), r[prefix + "signal"])
                    same(int(trade is not None), r[prefix + "bought"])
                    same(order["budget"] if order else 0, r[prefix + "reserved"])
                    same(trade["pnl"] if trade else 0, r[prefix + "pnl"])
                    if order and (
                        score <= 0
                        or ((order["status"] == "bought") != (trade is not None))
                    ):
                        raise ValueError("rejected order or missing fill")
                    if key == "regime" and order:
                        signals += 1
    if orders or trades or verify:
        raise ValueError("unreconciled records")
    same(count, summary["coverage"]["forecasts"])
    same(top_count, summary["quality"]["leaders"]["n"])
    same(signals, summary["accounts"]["regime"]["signals"])
    return {
        "forecasts": count,
        "eligible_leaders": top_count,
        "signals": signals,
        "ratios": len(ratios),
        "ok": True,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=("standard", "H", "both"), default="both")
    args = cli.parse_args()
    for first in (-105, 52, 100):
        if args.series == "both" or (first < 0) == (args.series == "H"):
            print(
                first, check(args.root / "selection16" / f"result_{first}"), flush=True
            )

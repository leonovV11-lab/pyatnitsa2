"""Independent audit of the V17 evidence, selections, and reserved amounts.

python research_launch_check_capture.py ROOT
Reads only the exported tables and equity arrays. No raw feed, models or bot.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict, deque
from datetime import datetime, timedelta
from itertools import groupby
from math import isclose, isfinite
from pathlib import Path

import numpy as np

POLICIES = {
    "capture": "",
    "dense": "dense_",
    "frequent": "frequent_",
    "earlier": "earlier_",
}
WEEK = 2016
CUT = 1968
SCALE = 100_000_000


def same(a, b):
    if not (
        isfinite(float(a))
        and isfinite(float(b))
        and isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-8)
    ):
        raise ValueError(f"audit mismatch: {a} vs {b}")


def conditions(r, t):
    base = float(r["entry_price"])
    qty = float(r["entry_cap"])
    due = int(r["due"])
    prev = int(r["old_due"])
    close = r["trigger_close"]
    low, high = r["previous_min_close"], r["previous_max_close"]
    now, old = r["exit_trigger"], r["old_exit_trigger"]
    if not all(isfinite(v) for v in (qty, base, float(r["net"]), float(r["old_net"]))):
        raise ValueError("non-finite settlement")
    if not qty:
        if (
            base
            or due
            or prev
            or close != ""
            or low != ""
            or high != ""
            or now != old
            or now not in ("inactive", "outside")
            or float(r["net"])
            or float(r["old_net"])
        ):
            raise ValueError("unexpected sale for missing purchase")
        return False
    if not (
        qty > 0
        and base > 0
        and 3 <= due <= prev <= CUT - t + 1
        and old in ("stop", "time", "gap")
    ):
        raise ValueError("invalid entry or timing")
    upper = base * (1.04 - 1e-14)
    lower = base * (0.975 + 1e-14)
    if due > 3:
        if not lower < float(low) <= float(high) < upper:
            raise ValueError("late trigger")
    elif low != "" or high != "":
        raise ValueError("unexpected price before entry")
    if close == "":
        reason = "gap"
    elif not (isfinite(float(close)) and float(close) > 0):
        raise ValueError("invalid trigger")
    elif float(close) >= upper:
        reason = "take"
    elif float(close) <= lower:
        reason = "stop"
    elif t + due - 2 == CUT - 1:
        reason = "time"
    else:
        raise ValueError("no exit at this close")
    if reason != now or (now != "take" and (due != prev or old != now)):
        raise ValueError("inconsistent exit")
    if due == prev:
        same(r["old_net"], r["net"])
    return reason == "take"


def payoff(r, prefix):
    f, p, g, l = [
        float(r[prefix + x])
        for x in ("p_fill", "p_win_if_filled", "mean_gain", "mean_loss")
    ]
    if not (0 <= f <= 1 and 0 <= p <= 1 and g >= 0 and 0 <= l <= 1):
        raise ValueError("invalid probability or payoff")
    same(f * p, r[prefix + "p_positive"])
    same(f * (p * g - (1 - p) * l), r[prefix + "expected_net"])
    same(int(float(r[prefix + "expected_net"]) > 0), r[prefix + "approved"])


def eligible(ranked, prefix, now, cash, nav, held, last):
    """First two possible orders with a 10% reserve and a 24 h re-entry gap."""
    result = {}
    free = max(cash - 0.1 * nav, 0.0)
    for r in ranked:
        if len(result) == 2 or len(result) + len(held) >= 16:
            break
        k = r["asset"]
        if (
            float(r[prefix + "expected_net"]) <= 0
            or k in held
            or k in result
            or (k in last and now - last[k] < 288)
        ):
            continue
        amount = min(free, 0.1 * nav, 0.001 * float(r["hourly_usdt"]))
        if amount >= 10.02:
            result[k] = amount
            free -= amount
    return result


def order(rows, prefix):
    ranked = sorted(
        rows,
        key=lambda r: (
            -float(r["model_budget"]) * float(r[prefix + "expected_net"]),
            r["asset"],
        ),
    )
    for i, r in enumerate(ranked, 1):
        same(r[prefix + "rank"], i)
    return ranked


class Cash:
    def __init__(self, events):
        self.flow = deque(events)
        self.held = {}
        self.last = {}
        self.money = 1000.0
        self.previous = None

    def through(self, t):
        while self.flow and int(self.flow[0]["tick"]) < t:
            e = self.flow.popleft()
            when = int(e["tick"])
            if self.previous is not None and when < self.previous:
                raise ValueError("unordered fills")
            self.previous = when
            self.money += float(e["amount"])
            a = e["asset"]
            q = round(float(e["units"]) * SCALE)
            if self.money < -1e-8 or q <= 0:
                raise ValueError("negative cash or quantity")
            if e["side"] == "buy":
                if a in self.held:
                    raise ValueError("duplicate position")
                self.held[a] = q
                self.last[a] = when - 1
            elif e["side"] in ("sell", "writeoff") and self.held.get(a, 0) >= q:
                self.held[a] -= q
                if not self.held[a]:
                    del self.held[a]
            else:
                raise ValueError("invalid sale")
        return self


def partition(path):
    rows = defaultdict(list)
    with path.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            if r["policy"] not in POLICIES:
                raise ValueError("unknown policy")
            rows[r["policy"]].append(r)
    return rows


def keyed(path):
    out = {}
    for k, data in partition(path).items():
        for r in data:
            key = k, r["signal"], r["asset"]
            if key in out:
                raise ValueError("duplicate order")
            out[key] = r
    return out


def check(path):
    log = json.loads((path / "summary.json").read_bytes())
    first, stop = log["first"], log["stop"]
    with np.load(path / "equity.npz", allow_pickle=False) as panels:
        nav = {name: panels[name] for name in POLICIES}
    receipts = partition(path / "fills.csv")
    ledger = {k: Cash(receipts[k]) for k in POLICIES}
    orders = keyed(path / "orders.csv")
    trades = keyed(path / "trades.csv")
    total = targets = signals = 0
    last = None
    start = datetime.fromisoformat(log["from_msk"] + "T00:00:00+03:00")
    with gzip.open(path / "forecasts.csv.gz", "rt", encoding="utf8", newline="") as f:
        for stamp, group in groupby(csv.DictReader(f), lambda r: r["time_msk"]):
            dt = datetime.fromisoformat(stamp)
            elapsed = (dt - start).total_seconds() / 300
            now = first * WEEK + int(elapsed)
            if (
                dt.utcoffset() != timedelta(hours=3)
                or dt.weekday() >= 5
                or now % 48
                or elapsed % 1
                or not first * WEEK <= now < stop * WEEK
                or (last is not None and now <= last)
            ):
                raise ValueError("non-chronological clock")
            last = now
            obs = list(group)
            total += len(obs)
            if len({r["asset"] for r in obs}) != len(obs):
                raise ValueError("duplicate asset")
            ranks = {
                k: order(obs, POLICIES[k]) for k in ("capture", "dense", "frequent")
            }
            ranks["earlier"] = ranks["frequent"]
            for r in obs:
                if int(r["scored"]) != 1:
                    raise ValueError("incomplete observations")
                targets += int(conditions(r, now % WEEK))
                same(min(100.0, 0.001 * float(r["hourly_usdt"])), r["model_budget"])
                for prefix in ("", "dense_", "frequent_"):
                    payoff(r, prefix)
                same(r["p_fill"], r["dense_p_fill"])
            for key, prefix in POLICIES.items():
                state = ledger[key].through(now)
                column = "frequent_" if key == "earlier" else prefix
                expect = eligible(
                    ranks[key],
                    column,
                    now,
                    state.money,
                    nav[key][int(elapsed)],
                    state.held,
                    state.last,
                )
                for r in obs:
                    symbol = r["asset"]
                    idx = key, stamp, symbol
                    entry = orders.pop(idx, None)
                    fill = trades.pop(idx, None)
                    proposed = symbol in expect
                    same(int(proposed), r[prefix + "signal"])
                    same(int(fill is not None), r[prefix + "bought"])
                    same(expect.get(symbol, 0), r[prefix + "reserved"])
                    same(fill["pnl"] if fill else 0, r[prefix + "pnl"])
                    if proposed != (entry is not None):
                        raise ValueError("inconsistent admissible orders")
                    if entry:
                        signals += 1
                        same(expect[symbol], entry["budget"])
                        same(entry["reference"], r["price"])
                        if (entry["status"] == "bought") != (fill is not None):
                            raise ValueError("unmatched purchase")
                    if fill:
                        same(fill["buy"], r["entry_price"])
                        newer = key in ("capture", "earlier")
                        suffix = "" if newer else "old_"
                        if (
                            fill["why"] != r[suffix + "exit_trigger"]
                            or float(fill["units"]) > float(r["entry_cap"]) + 1e-10
                        ):
                            raise ValueError("exit or quantity differs")
                        j = now + int(r[suffix + "due"])
                        if not j + 1 <= int(fill["exit_tick"]) <= j + 6:
                            raise ValueError("sale not in the permitted window")
    for key, book in ledger.items():
        book.through(stop * WEEK)
        if book.held or book.flow:
            raise ValueError("unsettled portfolio")
        same(book.money, nav[key][-1])
    if orders or trades:
        raise ValueError("unmatched records")
    same(total, log["coverage"]["forecasts"])
    return {
        "forecasts": total,
        "target_exits_in_labels": targets,
        "orders_all_policies": signals,
        "ok": True,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=("standard", "H", "both"), default="both")
    args = cli.parse_args()
    for w in (-105, 52, 100):
        if args.series == "both" or (args.series == "H") == (w < 0):
            print(w, check(args.root / "capture17" / f"result_{w}"), flush=True)

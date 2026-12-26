"""A second, vector-based reconciliation of the event study and frozen reservations."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import groupby
from math import floor, inf, isclose
from pathlib import Path

import numpy as np

from research_pressure_study import checksums
from research_radar_data import WARMUP, BinancePanel, BybitPanel

IN = 1.0015 * 1.002
OUT = 0.9985 * 0.998
EPS = 1e-7
MODES = ("primary", "ungated")


def table(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def same(x, y):
    if not isclose(float(x), float(y), rel_tol=2e-11, abs_tol=1e-8):
        raise ValueError(f"account mismatch {x} {y}")


class Replay:
    def __init__(self, panel, folder: Path):
        self.start, self.end = panel.start, panel.end
        self.folder = folder
        self.mode = folder.name
        self.n = (self.end - self.start) // 60
        self.trades = {}
        self.buys = defaultdict(list)
        self.sells = defaultdict(list)
        self.by_asset = defaultdict(list)
        self.cash = np.zeros(self.n + 1)
        self.assets = np.zeros(self.n + 1)
        self.exposure = np.zeros(self.n + 1)
        self.losses = np.zeros(self.n + 1)
        self.slots = np.zeros(self.n + 1, dtype=int)
        self.states = Counter()
        self.sessions = 0
        self.risk_checks = 0
        self.loaded = set()
        self.matched = set()
        for r in table(folder / "trades.csv"):
            t = int(r["stamp"])
            asset = r["asset"]
            a, b = int(r["entry_at"]), int(r["exit_at"])
            if (
                a != t + 60
                or b <= a
                or t < self.start
                or b > self.end
                or t % 60
                or b % 60
                or (self.sells[asset] and self.sells[asset][-1] >= a)
            ):
                raise ValueError("incorrect clock or simultaneous use")
            self.by_asset[asset].append(r)
            self.trades[t, asset] = r
            self.buys[asset].append(a)
            self.sells[asset].append(b)

    def capture(self, symbol, x):
        if symbol in self.loaded:
            raise ValueError("repeated raw input")
        self.loaded.add(symbol)
        for trade in self.by_asset.get(symbol, ()):
            a = (int(trade["entry_at"]) - self.start) // 60
            b = (int(trade["exit_at"]) - self.start) // 60
            off = WARMUP // 60
            q = float(trade["quantity"])
            if not q > 0 or abs(q * 1e8 - round(q * 1e8)) > max(1e-5, q * 1e-7):
                raise ValueError("unrounded amount")
            price = x[a + off, 0]
            sell = 0.0 if trade["exit"] == "writeoff" else x[b + off, 0]
            same(price, trade["buy_mid"])
            same(sell, trade["sell_mid"])
            marks = x[off + a : off + b, 3].copy() * OUT * q
            if b == self.n:
                marks[-1] = 0.0
            cost = q * price * IN
            gain = q * sell * OUT - cost
            same(cost, trade["cost"])
            same(gain, trade["pnl"])
            same(100 * gain / cost, trade["net_pct"])
            same((sell - price) * q, trade["gross"])
            same((price + sell) * q * 0.0015, trade["impact"])
            same((price * 1.0015 + sell * 0.9985) * q * 0.002, trade["fees"])
            self.cash[a + 1] -= cost
            self.assets[a + 1 : b + 1] += marks
            self.slots[a + 1 : b + 1] += 1
            self.exposure[a + 1 : b + 1] += np.maximum(marks, cost)
            if b < self.n:
                self.cash[b + 1] += q * sell * OUT
                self.losses[b + 1] += max(0.0, -gain)

    def valuation(self):
        if not self.by_asset.keys() <= self.loaded:
            raise ValueError("unpriced holding")
        self.cash = np.cumsum(self.cash) + 1000
        self.nav = self.cash + self.assets
        with np.load(self.folder / "clock.npz", allow_pickle=False) as clock:
            if (
                not np.array_equal(self.slots, clock["active"])
                or max(self.slots) > 16
                or min(self.cash) < -EPS
                or not np.allclose(clock["cash"], self.cash, atol=EPS, rtol=0)
                or not np.allclose(clock["nav"], self.nav, atol=EPS, rtol=0)
            ):
                raise ValueError("position or cash totals differ")
            self.err = float(np.max(abs(clock["nav"] - self.nav)))
            # The clock has been independently checked. Recover exact floating-point
            # inputs for the rounding rule after comparing both account paths.
            self.free0 = clock["cash"]
            self.nav0 = clock["nav"]
        self.losses[::1440] = 0.0
        self.spent = self.losses[:-1].reshape(-1, 1440).cumsum(axis=1).ravel()

    def batch(self, stamp, events):
        t = stamp + 60
        inside = t < self.end - 9 * 60
        if inside:
            i = (t - self.start) // 60
            left = 0.015 * self.nav0[i // 1440 * 1440] - self.spent[i]
            room = min(self.free0[i], left / 0.05 - self.exposure[i])
            nav = self.nav0[i]
            slots = self.slots[i]
        else:
            room = nav = slots = 0
        for a, b in events:
            symbol = a["asset"]
            key = stamp, symbol
            prior = bisect_left(self.buys[symbol], t) - 1
            if not inside:
                reason = "boundary"
            elif self.mode == "primary" and a["accepted"] != "True":
                reason = (
                    "insufficient"
                    if int(a["days"]) < 20 or int(a["count"]) < 30
                    else "no_edge"
                )
            elif prior >= 0 and self.sells[symbol][prior] >= t:
                reason = "held"
            elif slots >= 16:
                reason = "slots"
            else:
                self.risk_checks += 1
                cap = min(
                    room, nav * 0.20, nav * 0.003 / 0.05, float(a["turnover"]) * 0.001
                )
                if cap < 10 * 1.002:
                    reason = "budget"
                else:
                    slots += 1
                    room -= cap
                    reason = b["actual_state"]
                    if reason in ("sold", "writeoff"):
                        buy = float(b["actual_buy"])
                        q = floor(1e8 * cap / (buy * IN)) / 1e8
                        reason = "bought" if q * buy * 1.0015 >= 10 else "minimum"
                        if reason == "bought":
                            trade = self.trades.get(key)
                            if not trade or trade["exit"] != b["actual_state"]:
                                raise ValueError("unknown transaction")
                            same(trade["entry_at"], b["actual_entry"])
                            same(trade["exit_at"], b["actual_exit"])
                            same(trade["buy_mid"], b["actual_buy"])
                            same(trade["sell_mid"], b["actual_sell"])
                            if (
                                abs(float(trade["quantity"]) - q) * buy * IN
                                > EPS + buy * IN * 1e-8
                            ):
                                raise ValueError("reservation size differs")
                            self.matched.add(key)
                    elif reason not in ("inactive", "outside"):
                        raise ValueError("unknown fill")
            if b[self.mode] != reason:
                raise ValueError(
                    f"priority or budget mismatch {self.mode} {stamp} {symbol}"
                )
            self.states[reason] += 1

    def finish(self, report):
        if set(self.trades) != self.matched or self.states != report["reasons"]:
            raise ValueError("incomplete state history")
        hits = 0
        for name, step in (("days", 1440), ("weeks", 10080)):
            counts = Counter(
                (s + 60 - self.start) // (step * 60) for s, _ in self.trades
            )
            for j, w in zip(
                range(0, self.n, step),
                table(self.folder / (name + ".csv")),
                strict=True,
            ):
                a, b = self.nav[j], self.nav[j + step]
                portion = self.nav[j : j + step + 1]
                same(w["stamp"], self.start + 60 * j)
                same(w["start_nav"], a)
                same(w["end_nav"], b)
                same(w["pnl"], b - a)
                same(w["open"], self.slots[j + step])
                same(w["entries"], counts[j // step])
                same(w["return_pct"], 100 * (b / a - 1))
                same(
                    w["drawdown_pct"],
                    100 * (portion / np.maximum.accumulate(portion) - 1).min(),
                )
                if w["hit"] != str(bool(b >= 1.05 * a)):
                    raise ValueError("wrong target denominator")
                if name == "weeks":
                    hits += int(b >= 1.05 * a)
        same(report["end"], self.nav[-1])
        same(report["target_weeks"], hits)
        same(report["entries"], len(self.matched))
        for k in ("gross", "fees", "impact", "pnl", "cost"):
            same(report[k], sum(float(p[k]) for p in self.trades.values()))
        return {
            "decisions": self.states.total(),
            "risk_checks": self.risk_checks,
            "purchases": len(self.trades),
            "marks": len(self.nav),
            "max_error": self.err,
            "goal_weeks": hits,
            "end": float(self.nav[-1]),
        }


def check_accounts(panel, root, validate):
    if checksums(root) != json.loads((root / "hashes.json").read_text("utf8")):
        raise ValueError("output digests changed")
    summary = json.loads((root / "summary.json").read_text("utf8"))
    modes = {k: Replay(panel, root / k) for k in MODES}

    def callback(symbol, x):
        for book in modes.values():
            book.capture(symbol, x)

    result = validate(panel, root, record=callback)
    for book in modes.values():
        if book.loaded != set(panel.names):
            raise ValueError("incomplete source reconstruction")
        book.valuation()
    rows = zip(
        table(root / "forecasts.csv.gz"), table(root / "outcomes.csv.gz"), strict=True
    )

    def priority(pair):
        r = pair[0]
        return (
            -float(r["adjusted"]) if r["adjusted"] else inf,
            -float(r["move"]),
            r["asset"],
        )

    for stamp, items in groupby(rows, key=lambda z: int(z[0]["stamp"])):
        events = sorted(items, key=priority)
        for book in modes.values():
            book.batch(stamp, events)
    return {
        "market": result,
        "accounts": {k: b.finish(summary["accounts"][k]) for k, b in modes.items()},
    }


if __name__ == "__main__":
    from research_radar_verify import verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("december", type=Path)
    parser.add_argument("bybit", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    results = {}
    for venue in (BinancePanel(a.previous, a.december), BybitPanel(a.bybit)):
        results[venue.venue] = check_accounts(venue, a.out / venue.venue, verify)
    print(json.dumps(results, indent=2, allow_nan=False))

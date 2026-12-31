"""One-pass OKX return alerts. Observations survive weekly block boundaries."""

from __future__ import annotations

import math

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_universe_cash import threshold, traded
from research_launch_universe_features import HOUR

DECISIONS = ("tick", "symbol", "kind", "reference", "hour", "origin", "rank")
WATCHES = (
    "origin",
    "symbol",
    "reference",
    "hour",
    "ratio",
    "drop",
    "returned",
    "status",
)
EXPIRY = 72


def request(t, r, kind, price, hour, rank):
    return {
        "tick": t,
        "symbol": r["symbol"],
        "kind": kind,
        "reference": float(price),
        "hour": float(hour),
        "origin": r["origin"],
        "rank": rank,
    }


class Watch:
    def __init__(self, names):
        self.idx = {k: i for i, k in enumerate(names)}
        self.waiting: dict[int, dict] = {}
        self.watches: list[dict] = []
        self.next = None
        self.closed = False

    def due(self, t, data):
        selected = []
        for i, r in list(self.waiting.items()):
            row = data[-1, i]
            age = t - r["origin"]
            require(1 <= age <= EXPIRY, "missing watch step")
            if not np.isfinite(row).all():
                r["status"] = "gap"
            elif traded(row):
                last = float(row[3])
                if r["drop"] < 0:
                    if threshold(last, r["reference"], 97, True):
                        r["drop"] = t
                elif last >= r["reference"]:
                    r["returned"] = t
                    hour = math.fsum(data[:, i, 5])
                    if hour >= 20000 and (data[-3:, i, 5] > 0).all():
                        r["status"] = "rank"
                        selected.append((r, last, hour))
                    else:
                        r["status"] = "liquidity"
            if age == EXPIRY and r["status"] == "waiting":
                r["status"] = "no_drop" if r["drop"] < 0 else "no_return"
            if r["status"] != "waiting":
                del self.waiting[i]
        selected.sort(key=lambda p: (-p[0]["ratio"], p[0]["symbol"]))
        rows = []
        for rank, (r, price, hour) in enumerate(selected[:2], 1):
            r["status"] = "reclaim"
            rows.append(request(t, r, "reclaim", price, hour, rank))
        return rows

    def decide(self, t, history, events):
        require(
            not self.closed
            and (self.next is None or t == self.next)
            and history.shape == (HOUR, len(self.idx), 6),
            "discontinuous watch",
        )
        self.next = t + 1
        due = self.due(t, history)
        fresh = []
        for e in events:
            if e["decision"] != "alert":
                continue
            i = self.idx[e["symbol"]]
            require(
                i not in self.waiting
                and len(fresh) < 2
                and e["rank"] == len(fresh) + 1,
                "overlapping alert",
            )
            record = {
                "origin": t,
                "symbol": e["symbol"],
                "reference": e["reference"],
                "hour": e["hour"],
                "ratio": e["ratio"],
                "drop": -1,
                "returned": -1,
                "status": "waiting",
            }
            self.watches.append(record)
            self.waiting[i] = record
            fresh.append(
                request(t, record, "immediate", e["reference"], e["hour"], e["rank"])
            )
        return fresh + due

    def finish(self):
        for p in self.waiting.values():
            p["status"] = "censored"
        self.waiting.clear()
        self.closed = True

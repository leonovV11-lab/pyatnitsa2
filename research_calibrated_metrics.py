"""Post-seal forecast diagnostics. Score both models on identical timestamps and labels."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import fmean

from research_calibrated_audit import cluster_mean
from research_calibrated_model import unit_net
from research_forecast_model import FACTOR
from research_forecast_quality import hac, interval_loss


def observe(r: dict, entry: float | None, exit_price: float | None) -> dict:
    out = {
        "entry_quote": entry,
        "exit_quote": exit_price,
        "actual": None,
        "proportional_net": None,
        "unit_net": None,
        "profitable": None,
    }
    if (r["p_net"] is None) != (r["v2"]["p_net"] is None):
        raise ValueError("Models do not cover the same universe")
    if r["p_net"] is None:
        return dict(out, outcome="no_quote")
    if entry is None:
        return dict(out, outcome="missing_entry")
    if exit_price is None:
        return dict(out, outcome="missing_exit")
    net = unit_net(entry, exit_price)
    raw = exit_price / entry - 1
    return {
        "entry_quote": entry,
        "exit_quote": exit_price,
        "actual": raw,
        "proportional_net": (1 + raw) * FACTOR - 1,
        "unit_net": net,
        "outcome": "scored",
        "profitable": net > 0,
    }


def compare_trades(a: dict, b: dict) -> dict:
    pairs = list(zip(a["weeks"], b["weeks"], strict=True))
    if not pairs or any(x["start"] != y["start"] for x, y in pairs):
        raise ValueError("Different calendars")
    return hac([x["ratio"] - y["ratio"] for x, y in pairs])


def _paired(rows: list[dict[str, float]], field: str) -> dict:
    n = sum(c["n"] for c in rows)
    if not n:
        return {"mean": None, "lo": None, "hi": None}
    mu = math.fsum(c[field] for c in rows) / n
    if sum(c["n"] > 0 for c in rows) < 4:
        return {"mean": mu, "lo": None, "hi": None}
    return hac([mu + (c[field] - c["n"] * mu) * len(rows) / n for c in rows])


@dataclass
class Quality:
    sums: dict[int, dict[str, float]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(float))
    )
    bins: dict[tuple[str, int], dict[str, float]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(float))
    )
    counts: Counter = field(default_factory=Counter)

    def add(self, r: dict, result: dict):
        self.counts[result["outcome"]] += 1
        if result["outcome"] != "scored":
            return
        x = result["actual"]
        y = int(result["profitable"])
        flag = "up" if x > 0 else "down" if x < 0 else "flat"
        naive = r["v2"]["prior_net"]
        bucket = self.sums[r["stamp"]]
        bucket["n"] += 1
        bucket["win"] += y
        bucket["gross_up"] += int(x > 0)
        bucket["prior_p"] += naive
        bucket["prior_brier"] += (naive - y) ** 2
        bucket["rounding_flips"] += int((result["proportional_net"] > 0) != bool(y))
        for key, d in (("v1", r), ("v2", r["v2"])):
            p = d["p_net"]
            lo, mid, hi = d["low"], d["median"], d["high"]
            if (
                not 0 <= p <= d["p_up"] + 1e-12
                or not 0 <= d["p_up"] <= 1
                or not lo <= mid <= hi
            ):
                raise ValueError("Invalid probability or interval")
            bucket[key + "_p"] += p
            bucket[key + "_brier"] += (p - y) ** 2
            bucket[key + "_log_loss"] -= math.log(max(1e-12, p if y else 1 - p))
            bucket[key + "_up_brier"] += (d["p_up"] - int(x > 0)) ** 2
            bucket[key + "_direction"] += int(d["direction"] == flag)
            bucket[key + "_mae"] += abs(x - mid)
            bucket[key + "_coverage"] += int(lo <= x <= hi)
            bucket[key + "_width"] += hi - lo
            bucket[key + "_interval_loss"] += interval_loss(lo, hi, x)
            b = self.bins[key, min(9, int(p * 10))]
            b["n"] += 1
            b["p"] += p
            b["wins"] += y
        bucket["delta"] += (r["v2"]["p_net"] - y) ** 2 - (r["p_net"] - y) ** 2
        bucket["vs_prior"] += (r["v2"]["p_net"] - y) ** 2 - (naive - y) ** 2

    def finish(self, stamps: list[int]) -> dict:
        if set(self.sums) - set(stamps) or sorted(set(stamps)) != stamps:
            raise ValueError("Calendar mismatch")
        groups = [self.sums[t] for t in stamps]
        n = self.counts["scored"]
        out: dict = {
            "rows": sum(self.counts.values()),
            "scored": n,
            "no_quote": self.counts["no_quote"],
            "missing_entry": self.counts["missing_entry"],
            "missing_exit": self.counts["missing_exit"],
            "weeks": sum(c["n"] > 0 for c in groups),
            "win": None,
            "v1_p": None,
            "v2_p": None,
            "delta_brier": _paired(groups, "delta"),
            "vs_prior": _paired(groups, "vs_prior"),
        }
        if n:
            out.update(
                {
                    k: math.fsum(c[k] for c in groups) / n
                    for k in set().union(*(g.keys() for g in groups))
                    if k not in {"n", "delta", "vs_prior", "rounding_flips"}
                }
            )
            out["rounding_flips"] = sum(c["rounding_flips"] for c in groups)
            for key in ("v1", "v2"):
                bins = []
                for i in range(10):
                    b = self.bins[key, i]
                    if b["n"]:
                        bins.append(
                            {
                                "bin": i,
                                "n": int(b["n"]),
                                "p": b["p"] / b["n"],
                                "win": b["wins"] / b["n"],
                            }
                        )
                out[key + "_bins"] = bins
                out[key + "_ece"] = (
                    math.fsum(b["n"] * abs(b["p"] - b["win"]) for b in bins) / n
                )
        return out


@dataclass
class Observation:
    """Score predictions on actual simulated fills of each rule, including write-offs."""

    orders: int = 0
    data: list[tuple[int, float, float, int]] = field(default_factory=list)

    def add(self, r: dict, trade: dict | None):
        if trade is not None and (trade["signal"], trade["venue"], trade["symbol"]) != (
            r["stamp"],
            r["venue"],
            r["symbol"],
        ):
            raise ValueError("Wrong ledger row")
        self.orders += 1
        if trade is None:
            return
        self.data.append(
            (r["stamp"], r["p_net"], r["v2"]["p_net"], int(trade["net"] > 0))
        )

    def calibration(self, second: bool) -> list[dict]:
        groups = defaultdict(list)
        for stamp, a, b, y in self.data:
            p = b if second else a
            groups[min(9, int(10 * p))].append((p, y))
        return [
            {
                "bin": i,
                "n": len(group),
                "p": fmean(p for p, y in group),
                "win": fmean(y for p, y in group),
            }
            for i, group in sorted(groups.items())
        ]

    def finish(self, stamps: list[int]) -> dict:
        n = len(self.data)
        wins = sum(y for t, a, b, y in self.data)
        gap1 = cluster_mean([(t, a - y) for t, a, b, y in self.data], stamps)
        gap2 = cluster_mean([(t, b - y) for t, a, b, y in self.data], stamps)
        return {
            "orders": self.orders,
            "v1_bins": self.calibration(False),
            "v2_bins": self.calibration(True),
            "trades": n,
            "unfilled": self.orders - n,
            "wins": wins,
            "win": wins / n if n else None,
            "v1_p": fmean(a for t, a, b, y in self.data) if n else None,
            "v2_p": fmean(b for t, a, b, y in self.data) if n else None,
            "v1_brier": fmean((a - y) ** 2 for t, a, b, y in self.data) if n else None,
            "v2_brier": fmean((b - y) ** 2 for t, a, b, y in self.data) if n else None,
            "gap1": gap1,
            "gap2": gap2,
            "delta_brier": cluster_mean(
                [(t, (b - y) ** 2 - (a - y) ** 2) for t, a, b, y in self.data], stamps
            ),
        }

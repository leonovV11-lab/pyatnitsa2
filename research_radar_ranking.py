"""Descriptive checks of forecast discrimination and ranking; no new entry policy.

For every minute choose the leader before checking ANY forward returns. Compare
it with other executable paths only when both sides are observed. An ex-post
constant is shown solely as a fit reference, never as an investable forecast.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from itertools import groupby
from math import fsum, inf
from pathlib import Path
from statistics import fmean

from research_crossspot_signals import WEEK
from research_pressure_study import checksums


class Probability:
    def __init__(self):
        self.pairs: dict[float, Counter] = defaultdict(Counter)

    def add(self, p, win):
        if not 0 <= p <= 1:
            raise ValueError("invalid probability")
        self.pairs[p][bool(win)] += 1

    def result(self):
        negatives = wins = 0
        concordance = 0.0
        losses = []
        predictions = []
        for p, c in sorted(self.pairs.items()):
            a, b = c[True], c[False]
            predictions.append(p * (a + b))
            losses.append((1 - p) ** 2 * a + p**2 * b)
            concordance += a * (negatives + 0.5 * b)
            wins += a
            negatives += b
        n = wins + negatives
        if not n:
            return {"n": 0}
        actual = wins / n
        return {
            "n": n,
            "estimated": fsum(predictions) / n,
            "actual": actual,
            "brier": fsum(losses) / n,
            "constant_ex_post": actual * (1 - actual),
            "roc_auc": concordance / (wins * negatives) if wins * negatives else None,
        }


def paired(rows):
    """One conditional comparison per minute; do not replace a missed leader."""
    rank, other = [], []
    missing = no_other = total = 0
    for choices in rows:
        if len(choices) < 2:
            continue
        total += 1
        seq = sorted(choices, key=lambda item: item[:3])
        top = seq[0][-1]
        if top is None:
            missing += 1
            continue
        values = [x[-1] for x in seq[1:] if x[-1] is not None]
        if not values:
            no_other += 1
            continue
        rank.append(top * 100)
        other.append(fmean(values) * 100)
    return {
        "multi": total,
        "missed_leader": missing,
        "no_other": no_other,
        "paired": len(rank),
        "leader_mean_pct": fmean(rank) if rank else None,
        "others_mean_pct": fmean(other) if rank else None,
        "difference_pp": fmean(rank) - fmean(other) if rank else None,
    }


def stream(path):
    with gzip.open(path, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def review(root: Path, *, radar: bool):
    if checksums(root) != json.loads((root / "hashes.json").read_text("utf8")):
        raise ValueError("changed results")
    report = json.loads((root / "summary.json").read_text("utf8"))
    start = report["start"] if radar else report["panel"]["start"]
    end = report["end"] if radar else report["panel"]["end"]
    y = Probability()
    z = Probability()
    spread = defaultdict(list)
    count = 0
    field = "move" if radar else "taker"
    prefix = "actual_" if radar else ""
    completeness = Counter()
    data = zip(
        stream(root / "forecasts.csv.gz"), stream(root / "outcomes.csv.gz"), strict=True
    )
    for stamp, group in groupby(data, key=lambda a: int(a[0]["stamp"])):
        if stamp < start or stamp >= end:
            raise ValueError("outside study")
        choices = []
        for row, out in group:
            if (row["stamp"], row["asset"]) != (out["stamp"], out["asset"]):
                raise ValueError("identity mismatch")
            count += 1
            score = -float(row["adjusted"]) if row["adjusted"] else inf
            net = out[prefix + "net"]
            amount = None if net == "" else float(net)
            choices.append((score, -float(row[field]), row["asset"], amount))
            if amount is None:
                continue
            gross = float(out[prefix + "gross"])
            if row["p_win"] and row["p_up"]:
                z.add(float(row["p_win"]), amount > 0)
                y.add(float(row["p_up"]), gross > 0)
            completeness["executable"] += 1
            completeness["up"] += int(gross > 0)
            completeness["net"] += int(amount > 0)
            completeness["up_lost"] += int(gross > 0 >= amount)
        if len(choices) > 1:
            spread[(stamp - start) // WEEK].append(choices)
    modes = report["accounts"] if radar else report["modes"]
    result = {
        "observations": count,
        **completeness,
        "p_win": z.result(),
        "p_up": y.result(),
        "comparison": paired(rows for group in spread.values() for rows in group),
        "weekly": [
            {"stamp": start + i * WEEK, **paired(spread[i])}
            for i in range((end - start) // WEEK)
        ],
    }
    if count != (
        modes["primary"]["observations"] if radar else modes["primary"]["ideas"]
    ):
        raise ValueError("missing predictions")
    with (root / "ungated/trades.csv").open(encoding="utf8", newline="") as f:
        trades = list(csv.DictReader(f))
    parts = {}
    for name, test in (
        ("positive_net", lambda r: float(r["pnl"]) > 0),
        ("nonpositive_net", lambda r: float(r["pnl"]) <= 0),
        ("positive_price_only", lambda r: float(r["gross"]) > 0 >= float(r["pnl"])),
        ("net_under_0_1", lambda r: 0 < float(r["net_pct"]) < 0.1),
    ):
        selected = [r for r in trades if test(r)]
        parts[name] = {
            "count": len(selected),
            "pnl": fsum(float(r["pnl"]) for r in selected),
        }
    result["ungated"] = {**parts, "assets": len({r["asset"] for r in trades})}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rebound", type=Path)
    parser.add_argument("alerts", type=Path)
    a = parser.parse_args()
    print(
        json.dumps(
            {
                "rebound": review(a.rebound, radar=False),
                **{
                    venue: review(a.alerts / venue, radar=True)
                    for venue in ("binance", "bybit")
                },
            },
            allow_nan=False,
            indent=2,
        )
    )

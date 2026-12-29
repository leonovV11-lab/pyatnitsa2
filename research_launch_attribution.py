"""Post-hoc checks. Never imported by training, ranking or execution.

python research_launch_attribution.py ROOT [--series standard|G|H|all]
All comparisons use the same decision timestamp. When two signals compete, both
are excluded from controls. Unfilled attempts keep a zero payoff. Never trades
the matched baskets. Weekly sensitivity adds expenses back on identical fills,
with no changes to sizing, cash flows or thresholds on the original account.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime, timedelta
from itertools import groupby
from math import fsum, isclose, isfinite, log
from pathlib import Path
from statistics import fmean
from typing import Any

from research_launch_metrics import paired


def compare(rows, count=10):
    """Benchmark signals against contemporaneous non-signals of similar turnover."""
    others = []
    selected = []
    seen = set()
    if count < 1:
        raise ValueError("positive number of controls required")
    for r in rows:
        asset = r["asset"]
        vol = float(r["hourly_usdt"])
        net = float(r["net"])
        signal = int(r["signal"])
        if (
            asset in seen
            or int(r["scored"]) != 1
            or signal not in (0, 1)
            or not isfinite(vol)
            or not isfinite(net)
            or vol <= 0
        ):
            raise ValueError("unexpected duplicate, unscored or invalid observation")
        seen.add(asset)
        (selected if signal else others).append((log(vol), asset, net))
    if not (others and selected):
        return
    avg = fmean(r[2] for r in others)
    for level, _, payoff in selected:
        neighbors = sorted(others, key=lambda x: (abs(level - x[0]), x[1]))[:count]
        yield {
            "signal": payoff,
            "others": avg,
            "closest": fmean(r[2] for r in neighbors),
            "controls": len(neighbors),
        }


def contrasts(weeks):
    """One vote per week in paired differences. Empty weeks contribute zero."""
    obs = [r for w in weeks for r in w]
    result: dict[str, Any] = {
        "pairs": len(obs),
        "active_weeks": sum(bool(w) for w in weeks),
        "weeks": len(weeks),
        "fewer_than_ten": sum(r["controls"] < 10 for r in obs),
    }
    means = {}
    for key in ("signal", "others", "closest"):
        result["mean_" + key] = fmean(r[key] for r in obs) if obs else None
        means[key] = [fmean(r[key] for r in w) if w else 0.0 for w in weeks]
    for key in ("others", "closest"):
        result["difference_" + key] = (
            paired(means["signal"], means[key]) if len(weeks) >= 10 and obs else None
        )
    return result


def summary(rows):
    return {
        "n": len(rows),
        "wins": sum(float(r["pnl"]) > 0 for r in rows),
        **{
            k: fsum(float(r[k]) for r in rows)
            for k in ("pnl", "gross", "fees", "impact")
        },
    }


def period(stamp):
    dt = datetime.fromisoformat(stamp)
    if (
        dt.utcoffset() != timedelta(hours=3)
        or dt.weekday() >= 5
        or dt.minute
        or dt.hour % 4
    ):
        raise ValueError("bad time")
    return (dt.date() - timedelta(days=dt.weekday())).isoformat()


def money(weeks, trades):
    """Fixed fills, one largest winning trade removed for the entire period."""
    best = max(
        (t for t in trades if float(t["pnl"]) > 0),
        key=lambda r: float(r["pnl"]),
        default=None,
    )
    # Sensitivities keep the original amounts and each observed week's initial
    # equity. Removing all losing trades is hindsight, never an entry policy.
    positive = [float(t["pnl"]) for t in trades if float(t["pnl"]) > 0]
    nonpositive = [float(t["pnl"]) for t in trades if float(t["pnl"]) <= 0]
    win = fmean(positive) if positive else None
    loss = -fmean(nonpositive) if nonpositive else None
    result: dict[str, Any] = {
        "positive_pnl": fsum(positive),
        "nonpositive_pnl": fsum(nonpositive),
        "mean_win": win,
        "mean_loss": loss,
        "break_even_share_by_count": loss / (win + loss)
        if loss is not None and win is not None
        else None,
        "gains_only_hits": 0,
        "peak_gains_only": 0.0,
        "largest_win": {k: best[k] for k in ("asset", "signal", "pnl")}
        if best
        else None,
        "net_without_best": fsum(float(t["pnl"]) for t in trades if t is not best),
        "gross_hits": 0,
        "gross_losing_weeks": 0,
        "net_hits": 0,
        "hits_without_best": 0,
        "by_exit": {
            key: summary([r for r in trades if r["why"] == key])
            for key in sorted({r["why"] for r in trades})
        },
        "midnight": summary([r for r in trades if r["signal"][11:16] == "00:00"]),
        "other_hours": summary([r for r in trades if r["signal"][11:16] != "00:00"]),
    }
    buckets = defaultdict(list)
    for t in trades:
        buckets[period(t["signal"])].append(t)
    for w in weeks:
        a, b = float(w["begin"]), float(w["end"])
        batch = buckets.pop(w["week"], [])
        gross = fsum(float(t["gross"]) for t in batch)
        net = fsum(float(t["pnl"]) for t in batch)
        costs = fsum(float(t["fees"]) + float(t["impact"]) for t in batch)
        if (
            int(w["positions"])
            or not isclose(b - a, net, abs_tol=1e-7)
            or not isclose(net + costs, gross, abs_tol=1e-7)
        ):
            raise ValueError("fixed-trade attribution does not reconcile")
        if not a > 0:
            raise ValueError("nonpositive initial capital")
        gains = fsum(max(0.0, float(t["pnl"])) for t in batch)
        result["gains_only_hits"] += int(a + gains >= a * 1.05)
        result["peak_gains_only"] = max(result["peak_gains_only"], gains / a)
        result["gross_hits"] += int(a + gross >= a * 1.05)
        result["net_hits"] += int(b >= a * 1.05)
        result["gross_losing_weeks"] += int(gross < 0)
        adjusted = fsum(float(t["pnl"]) for t in batch if t is not best)
        result["hits_without_best"] += int(a + adjusted >= a * 1.05)
    if buckets:
        raise ValueError("trades outside study")
    return result


def analyze(base):
    meta = json.loads((base / "summary.json").read_bytes())
    policy = meta["primary"]

    def primary(name):
        with (base / name).open(encoding="utf8", newline="") as f:
            return [r for r in csv.DictReader(f) if r["policy"] == policy]

    weeks = primary("weeks.csv")
    trades = primary("trades.csv")
    matches = {r["week"]: [] for r in weeks}
    fills = {(r["signal"], r["asset"]): r for r in trades}
    account = meta["accounts"][policy]
    if len(fills) != len(trades) or len(matches) != len(weeks):
        raise ValueError("duplicate record")
    signals = observations = 0
    early = {0: [], 1: []}
    last = None
    with gzip.open(base / "forecasts.csv.gz", "rt", encoding="utf8", newline="") as f:
        for stamp, rows in groupby(csv.DictReader(f), lambda r: r["time_msk"]):
            if last and stamp <= last:
                raise ValueError("time order")
            last = stamp
            block = list(rows)
            observations += len(block)
            matches[period(stamp)].extend(compare(block))
            for r in block:
                signals += int(r["signal"])
                t = fills.pop((stamp, r["asset"]), None)
                if int(t is not None) != int(r["bought"]):
                    raise ValueError("purchase mismatch")
                if t:
                    early[int(r["early"])].append(t)
    if (
        fills
        or signals != account["signals"]
        or len(trades) != account["trades"]
        or observations != meta["coverage"]["forecasts"]
    ):
        raise ValueError("incomplete data")
    result = contrasts(list(matches.values()))
    result.update(money(weeks, trades))
    if result["net_hits"] != account["target_weeks"]:
        raise ValueError("threshold mismatch")
    result.update(
        {
            "early": summary(early[1]),
            "not_early": summary(early[0]),
            "signals": signals,
            "unmatched": signals - result["pairs"],
            "forecasts": observations,
            "policy": policy,
        }
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=("standard", "G", "H", "all"), default="all")
    args = cli.parse_args()
    for folder, spans in (
        ("payoff14", [-43, 0, 52, 100]),
        ("clock15", [-43, 0, 52, 100]),
        ("selection16", [-105, 52, 100]),
        ("capture17", [-105, 52, 100]),
    ):
        for first in spans:
            code = {-105: "H", -43: "G"}.get(first, "standard")
            if args.series not in (code, "all"):
                continue
            base = args.root / folder / f"result_{first}"
            data = analyze(base)
            out = base / "attribution.json"
            out.write_bytes(
                (
                    json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n"
                ).encode()
            )
            print(
                folder,
                first,
                data["pairs"],
                data["unmatched"],
                data["gross_hits"],
                flush=True,
            )

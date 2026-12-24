"""Reconcile old forecast probabilities with a closed simulated book. Local files only."""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from research_forecast_data import COMMON, FIRST, WEEK
from research_forecast_model import FACTOR
from research_forecast_quality import hac
from research_relay_study import digest

VIABLE = frozenset({"probability", "expectation", "candidate"})


def cluster_mean(samples: list[tuple[int, float]], stamps: list[int]) -> dict:
    """Ratio-of-sums CI, weekly influence and three Bartlett lags, retaining empty weeks."""
    if not stamps or sorted(set(stamps)) != stamps:
        raise ValueError("Invalid calendar")
    grouped: dict[int, list[float]] = {t: [] for t in stamps}
    for t, y in samples:
        if t not in grouped or not math.isfinite(y):
            raise ValueError("Unmatched sample")
        grouped[t].append(y)
    if not samples:
        return {"mean": None, "lo": None, "hi": None, "weeks": 0}
    mu = fmean(y for _, y in samples)
    weeks = sum(bool(v) for v in grouped.values())
    out: dict = {"mean": mu, "lo": None, "hi": None, "weeks": weeks}
    if weeks >= 4:
        adjusted = [
            mu + math.fsum(y - mu for y in g) * len(stamps) / len(samples)
            for g in grouped.values()
        ]
        ci = hac(adjusted)
        out.update(lo=ci["lo"], hi=ci["hi"])
    return out


def stage(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "p": None, "win": None, "wins": 0}
    return {
        "n": len(rows),
        "weeks": len({r["stamp"] for r in rows}),
        "p": fmean(r["p_net"] for r in rows),
        "win": fmean(r["model_net"] > 0 for r in rows),
        "wins": sum(r["model_net"] > 0 for r in rows),
        "forecast_up": fmean(r["p_up"] for r in rows),
        "up": fmean(r["actual"] > 0 for r in rows),
        "brier": fmean((r["p_net"] - int(r["model_net"] > 0)) ** 2 for r in rows),
        "value": fmean(r["model_net"] for r in rows),
    }


def decompose(rows: list[dict], stamps: list[int]) -> dict:
    """Two additive identities. Conditioning on a week/venue is descriptive, never causal."""
    pool = [r for r in rows if r["reason"] in VIABLE]
    groups = defaultdict(list)
    for r in pool:
        groups[r["stamp"], r["venue"]].append(r)
    summary = {k: stage(v) for k, v in groups.items()}
    chosen = [r for r in rows if r["selected"]]
    if not chosen or any(
        r["ledger"] is None or r["reason"] != "candidate" for r in chosen
    ):
        raise ValueError("Expected settled selections")
    refs = [summary[r["stamp"], r["venue"]] for r in chosen]
    matched = {k: fmean(r[k] for r in refs) for k in ("p", "win", "value")}
    sel = stage(chosen)
    actual = fmean(r["ledger"] for r in chosen)
    error = sel["p"] - actual
    price = sel["forecast_up"] - sel["up"]
    expense = sel["up"] - sel["win"] - (sel["forecast_up"] - sel["p"])
    extra = sel["win"] - actual
    premium = sel["p"] - matched["p"]
    lift = sel["win"] - matched["win"]
    common = matched["p"] - matched["win"]
    if (
        abs(price + expense + extra - error) > 1e-10
        or abs(common + premium - lift + extra - error) > 1e-10
    ):
        raise ArithmeticError("Inconsistent decomposition")
    return {
        "all": stage(rows),
        "viable": stage(pool),
        "threshold": stage([r for r in pool if r["reason"] != "probability"]),
        "candidates": stage([r for r in pool if r["reason"] == "candidate"]),
        "selected": sel,
        "ledger_win": actual,
        "gross_only": sum(r["actual"] > 0 and r["model_net"] <= 0 for r in chosen),
        "rounding_flips": sum((r["model_net"] > 0) != r["ledger"] for r in chosen),
        "price_error": price,
        "cost_error": expense,
        "execution_error": extra,
        "gap": error,
        "gap_ci": cluster_mean(
            [(r["stamp"], r["p_net"] - r["ledger"]) for r in chosen], stamps
        ),
        "matched": matched,
        "common_error": common,
        "uplift_expected": premium,
        "uplift_real": lift,
        "uplift_real_ci": cluster_mean(
            [
                (r["stamp"], int(r["model_net"] > 0) - b["win"])
                for r, b in zip(chosen, refs, strict=True)
            ],
            stamps,
        ),
        "by_venue": {
            v: stage([r for r in chosen if r["venue"] == v])
            for v in sorted({r["venue"] for r in chosen})
        },
        "by_half": [
            stage([r for r in chosen if r["stamp"] in part])
            for part in (stamps[: len(stamps) // 2], stamps[len(stamps) // 2 :])
        ],
        "bands": [
            stage([r for r in pool if a <= r["p_net"] < b])
            for a, b in (
                (0, 0.4),
                (0.4, 0.45),
                (0.45, 0.5),
                (0.5, 0.55),
                (0.55, 0.6),
                (0.6, 1.01),
            )
        ],
    }


def audit(path: Path) -> dict:
    """Rebuild the published funnel and link every selected row to its unique debit."""
    tape = path / "outcomes.csv.gz"
    book = path / "primary.json"
    legs = json.loads(book.read_bytes())["base"]["trades"]
    trades = {(t["signal"], t["venue"], t["symbol"]): t for t in legs}
    if len(trades) != len(legs):
        raise ValueError("Repeated trade")
    stamps = [FIRST + i * WEEK for i in range(COMMON)]
    seen = set()
    scored = []
    missing = 0
    with gzip.open(tape, "rt", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["primary"] != "True":
                continue
            key = (int(r["stamp"]), r["venue"], r["symbol"])
            if key in seen or key[0] not in stamps:
                raise ValueError("Duplicate or out of bounds")
            seen.add(key)
            selected = r["selected"] == "True"
            trade = trades.pop(key, None)
            if (trade is not None) != selected:
                raise ValueError("Unmatched selection")
            if r["outcome"] != "scored":
                if selected:
                    raise ValueError("Missing selected quote")
                missing += int(r["outcome"] != "unavailable")
                continue
            change = float(r["exit_quote"]) / float(r["entry_quote"]) - 1
            net = (1 + change) * FACTOR - 1
            if (
                abs(change - float(r["actual"])) > 1e-10
                or abs(net - float(r["model_net"])) > 1e-10
            ):
                raise ValueError("Invalid archived label")
            if trade and (
                abs(trade["credit"] - trade["debit"] - trade["net"]) > 1e-7
                or trade["net"] != float(r["primary_net"])
                or len(trade["buys"]) != 1
                or trade["buys"][0]["raw"] != float(r["entry_quote"])
                or len(trade["fills"]) != 1
                or trade["fills"][0]["raw"] != float(r["exit_quote"])
                or trade["entry"] != int(r["entry_time"])
                or trade["exit"] != int(r["exit_time"])
                or trade["lost"]
            ):
                raise ValueError("Old ledger or prices do not match")
            scored.append(
                {
                    "stamp": key[0],
                    "venue": key[1],
                    "reason": r["reason"],
                    "selected": selected,
                    "p_net": float(r["p_net"]),
                    "p_up": float(r["p_up"]),
                    "actual": change,
                    "model_net": net,
                    "ledger": trade["net"] > 0 if trade else None,
                }
            )
    if trades:
        raise ValueError("Orphaned trade")
    return dict(
        decompose(scored, stamps),
        missing=missing,
        ledger_sha=digest(book),
        outcomes_sha=digest(tape),
    )

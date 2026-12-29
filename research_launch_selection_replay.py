"""Walk-forward selection replay. A cash account is never reused across variants.

python research_launch_selection_replay.py ROOT --series standard
python research_launch_selection_replay.py ROOT --series H
"""

from __future__ import annotations

import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np

from research_launch_capacity_account import Account, check
from research_launch_clock import CLOCK, where
from research_launch_clock_fit import verified
from research_launch_clock_study import verify_comparator
from research_launch_metrics import paired
from research_launch_panel import STEP, monday, read_npz, safe_npz, stamp
from research_launch_payoff import FIELDS
from research_launch_payoff_study import actual_orders
from research_launch_selection import (
    PORTFOLIOS,
    SPANS,
    apply,
    available,
    decisions,
    factors,
    leaders,
    realized,
)
from research_launch_selection_history import frozen
from research_launch_study import compressed, table
from research_launch_tail import write
from research_launch_transfer import verified_marks

MEANS = ("mae", "raw_mae", "early", "predicted_win", "observed_win", "brier")
TOTALS = ("reserved", "forecast", "raw", "settled")


def inputs(root, first):
    if first == -105:
        return frozen(root)
    if first not in (52, 100):
        raise ValueError("unregistered selection period")
    return verified(root, "standard"), lambda w: verified_marks(where(root, w), w)


def prior(cache, fetch, w):
    span = available(w)
    for u in span:
        if u not in cache:
            cache[u] = fetch(u)
    return factors({u: cache[u] for u in span}, w)


def scope(mask, cash, raw, est, pnl, early, win):
    """All arrays use the same rows. PnL is already a cash amount."""
    b = cash[mask]
    base = b * raw[mask]
    score = b * est[mask]
    y = pnl[mask]
    if len(b) and (not np.isfinite(y + base + score).all() or (b <= 0).any()):
        raise ValueError("bad estimate or cash observations")
    res = {
        "n": len(b),
        "reserved": fsum(b),
        "forecast": fsum(score),
        "raw": fsum(base),
        "settled": fsum(y),
    }
    metrics = (
        abs(y - score),
        abs(y - base),
        early[mask],
        win[mask],
        y > 0,
        (win[mask] - (y > 0)) ** 2,
    )
    for k, a in zip(MEANS, metrics, strict=True):
        res[k] = float(np.mean(a)) if len(a) else None
    return res


def combine_rows(rows):
    n = sum(r["n"] for r in rows)
    totals = {k: fsum(r[k] for r in rows) for k in TOTALS}
    rates = {
        k: fsum(r["n"] * r[k] for r in rows if r["n"]) / n if n else None for k in MEANS
    }
    return {"n": n, **totals, **rates}


def header():
    return [
        "time_msk",
        "asset",
        "price",
        "hourly_usdt",
        *FIELDS[:-1],
        "raw_net",
        "median_4h",
        "leader",
        "rank",
        "expected_net",
        "approved",
        "signal",
        "bought",
        "reserved",
        "pnl",
        "model_budget",
        "net",
        "early",
        "scored",
        "entry_price",
        "model_capacity",
        "model_unsold",
        *[
            key + "_" + field
            for key in PORTFOLIOS[1:]
            for field in ("net_estimate", "signal", "bought", "reserved", "pnl")
        ],
    ]


def emit(f, w, x, d, p, a, scores, actual):
    dates = {t: stamp(w, t) for t in CLOCK}

    def ledger(key, i):
        signal, purchase, reserved, pnl = actual[key]
        return [int(signal[i]), int(purchase[i]), reserved[i], pnl[i]]

    for i, t in enumerate(x["tick"]):
        f.writerow(
            [
                dates[int(t)],
                x["names"][x["asset"][i]],
                x["reference"][i],
                x["turnover"][i],
                *p[i],
                a["median"][i],
                int(a["top"][i]),
                a["rank"][i],
                scores["regime"][i],
                int(scores["regime"][i] > 0),
                *ledger("regime", i),
                a["budget"][i],
                d["net"][i],
                int(x["early"][i]),
                1,
                d["entry_price"][i],
                d["entry_cap"][i],
                d["unfilled"][i],
                *[
                    value
                    for key in PORTFOLIOS[1:]
                    for value in (scores[key][i], *ledger(key, i))
                ],
            ]
        )


def trail(w, x, a, y):
    """Sufficient per-leader history to audit every ratio without the raw tape."""
    return [
        {
            "week": monday(w),
            "decision": stamp(w, int(x["tick"][i])),
            "asset": str(x["names"][x["asset"][i]]),
            "rank": int(a["rank"][i]),
            "regime": "up" if a["up"][i] else "down",
            "gain": float(a["budget"][i] * a["gain"][i]),
            "loss": float(a["budget"][i] * a["loss"][i]),
            "outcome": float(a["budget"][i] * y[i]),
        }
        for i in np.flatnonzero(a["top"])
    ]


def study(root: Path, first, stop):
    if (first, stop) not in SPANS:
        raise ValueError("invalid span")
    out = root / "selection16" / f"result_{first}"
    out.mkdir(parents=True, exist_ok=True)
    read, prices = inputs(root, first)
    accounts = {k: Account(first, stop) for k in PORTFOLIOS}
    cache = {}
    evidence = {}

    def past(w):
        x, d, c, p = read(w)
        a = leaders(x, c, p)
        evidence[w] = trail(w, x, a, d["net"])
        return realized(a, d["net"])

    observed = {"leaders": [], **{k + "_signals": [] for k in PORTFOLIOS}}
    history = []
    all_names = set()
    active = set()
    listed = set()
    counts = []
    n = 0
    with compressed(out / "forecasts.csv.gz") as f:
        f.writerow(header())
        for w in range(first, stop):
            weights = prior(cache, past, w)
            span = available(w)
            for state, record in weights.items():
                history.append(
                    {
                        "week": monday(w),
                        "first": monday(span.start),
                        "last": monday(span.stop - 1),
                        "weeks": len(span),
                        "regime": state,
                        **record,
                    }
                )
            x, d, c, p = read(w)
            a = leaders(x, c, p)
            plans = decisions(x, a, weights)
            scores = {k: apply(a, weights, k) for k in PORTFOLIOS}
            # Only after day-specific ordering and scores are fixed do the
            # portfolio accounts receive the current execution pathways.
            snapshot = prices(w)
            merged = {**x, **d}
            actual = {}
            for key, b in accounts.items():
                b.advance(w, merged, snapshot, plans[key][0])
                facts = actual_orders(x, b, w, clock=CLOCK)
                if (facts[0] & ~plans[key][3]).any():
                    raise ValueError("signal on a rejected proposal")
                actual[key] = facts
                observed[key + "_signals"].append(
                    scope(
                        facts[0],
                        facts[2],
                        a["score"],
                        scores[key],
                        facts[3],
                        x["early"],
                        p[:, 4],
                    )
                )
            emit(f, w, x, d, p, a, scores, actual)
            observed["leaders"].append(
                scope(
                    a["top"],
                    a["budget"],
                    a["score"],
                    scores["regime"],
                    a["budget"] * d["net"],
                    x["early"],
                    p[:, 4],
                )
            )
            cache[w] = realized(a, d["net"])
            evidence[w] = trail(w, x, a, d["net"])
            cov = c["coverage"][np.array(CLOCK) // STEP]
            counts.extend((cov >= 2).sum(1).tolist())
            active.update(x["names"][(cov >= 2).any(0)].tolist())
            listed.update(x["names"][(cov > 0).any(0)].tolist())
            all_names.update(x["names"][x["asset"]].tolist())
            n += len(p)
    totals = {k: b.totals() for k, b in accounts.items()}
    checks = {
        k: check(b, ((w, prices(w)) for w in range(first, stop)))
        for k, b in accounts.items()
    }
    if first >= 0:
        old = root / "clock15" / f"result_{first}"
        summary = json.loads((old / "summary.json").read_bytes())
        verify_comparator(
            totals["frequent"],
            accounts["frequent"].curve,
            summary["accounts"]["frequent"],
            read_npz(old / "equity.npz")["frequent"],
        )
    quality = {k: combine_rows(rows) for k, rows in observed.items()}
    for key, book in totals.items():
        sample = quality[key + "_signals"]
        if (
            sample["n"] != book["signals"]
            or abs(sample["settled"] - book["pnl"]) > 1e-7
        ):
            raise ValueError("signal-level mismatch")
    report = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": monday(stop),
        "primary": "regime",
        "accounts": totals,
        "checks": checks,
        "quality": quality,
        "coverage": {
            "ticks": len(counts),
            "forecasts": n,
            "scored": n,
            "eligible_symbols": len(all_names),
            "present": len(listed),
            "liquid_symbols": len(active),
            "liquid": sum(counts),
            "minimum_liquid": min(counts),
            "maximum_liquid": max(counts),
            "median_liquid": float(np.median(counts)),
        },
    }
    if stop - first >= 10:
        report["paired"] = {
            key: paired(
                [t["return"] for t in accounts["regime"].weeks],
                [t["return"] for t in accounts[key].weeks],
            )
            for key in PORTFOLIOS[1:]
        }
    safe_npz(out / "equity.npz", **{k: b.curve for k, b in accounts.items()})
    table(out / "factors.csv", history)
    used = set().union(*(set(available(i)) for i in range(first, stop)))
    table(out / "calibration.csv", [r for i in sorted(used) for r in evidence[i]])
    table(
        out / "quality.csv",
        [
            {"week": monday(w), "scope": k, **r}
            for k, rows in observed.items()
            for w, r in enumerate(rows, first)
        ],
    )
    for field in ("orders", "trades", "weeks", "fills"):
        table(
            out / (field + ".csv"),
            [
                {"policy": k, **r}
                for k, b in accounts.items()
                for r in getattr(b, field)
            ],
        )
    write(out / "summary.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=("standard", "H"), required=True)
    args = cli.parse_args()
    for a, b in SPANS:
        if (a < 0) == (args.series == "H"):
            result = study(args.root, a, b)
            for k, r in result["accounts"].items():
                print(
                    a,
                    k,
                    r["signals"],
                    r["trades"],
                    r["target_weeks"],
                    r["pnl"],
                    flush=True,
                )

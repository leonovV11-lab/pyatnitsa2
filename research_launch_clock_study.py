"""Compare unchanged V14 and five days of six four-hourly decision times.

python research_launch_clock_study.py ROOT --series standard
python research_launch_clock_study.py ROOT --series transfer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_capacity_account import Account, check
from research_launch_capacity_study import SPANS
from research_launch_clock import CLOCK, where
from research_launch_clock_fit import verified
from research_launch_horizon import TICKS
from research_launch_horizon_study import rank
from research_launch_metrics import paired
from research_launch_panel import STEP, monday, read_npz, safe_npz, stamp
from research_launch_paths import REASONS
from research_launch_payoff import FIELDS
from research_launch_payoff_study import actual_orders, arrays, diagnosis
from research_launch_study import compressed, table
from research_launch_tail import write
from research_launch_transfer import ACTIVE, verified_marks


def plans(x, p):
    if not np.isin(x["tick"], CLOCK).all():
        raise ValueError("outside clock")
    scores = rank(x, p[:, 5], False)
    midnight = {t: v for t, v in scores[0].items() if t in TICKS}
    return scores, midnight


def subset_quality(a, mask):
    out: dict = dict(diagnosis(a, mask))
    if out["n"]:
        out["early_move"] = float(np.mean(a["early"][mask]))
    return out


def verify_comparator(totals, curve, locked, reference):
    if totals != locked:
        raise ValueError("midnight portfolio differs")
    np.testing.assert_array_equal(curve, reference)


def emit(f, w, x, d, p, scores, facts, control):
    times = {t: stamp(w, t) for t in CLOCK}
    _, number, value, ok = scores
    signal, bought, reserved, pnl = facts
    for j, t in enumerate(x["tick"]):
        f.writerow(
            [
                times[int(t)],
                x["names"][x["asset"][j]],
                x["reference"][j],
                x["turnover"][j],
                *p[j],
                number[j],
                value[j],
                int(ok[j]),
                int(signal[j]),
                int(bought[j]),
                1,
                int(x["early"][j]),
                d["budget"][j],
                d["net"][j],
                int(d["entry_cap"][j] > 0),
                d["entry_price"][j],
                REASONS[d["why"][j]],
                d["unfilled"][j],
                reserved[j],
                pnl[j],
                int(t in TICKS),
                int(control[0][j]),
                int(control[1][j]),
                control[2][j],
                control[3][j],
            ]
        )


def account(root: Path, first, stop, read):
    out = root / "clock15" / f"result_{first}"
    out.mkdir(parents=True, exist_ok=True)
    books = {k: Account(first, stop) for k in ("frequent", "midnight")}
    names, active, listed = set(), set(), set()
    coverage = []
    quality = []
    sets = []
    source = where(root, first)
    with compressed(out / "forecasts.csv.gz") as f:
        f.writerow(
            [
                "time_msk",
                "asset",
                "price",
                "hourly_usdt",
                *FIELDS,
                "rank",
                "expected_usdt",
                "approved",
                "signal",
                "bought",
                "scored",
                "early",
                "model_budget",
                "net",
                "filled_model",
                "entry_price",
                "exit_trigger",
                "unsold_model_units",
                "reserved",
                "pnl",
                "midnight",
                "v14_signal",
                "v14_bought",
                "v14_reserved",
                "v14_pnl",
            ]
        )
        for w in range(first, stop):
            x, d, c, p = read(w)
            scores, midnight = plans(x, p)
            prices = verified_marks(source, w)
            merged = {**x, **d}
            books["frequent"].advance(w, merged, prices, scores[0])
            books["midnight"].advance(w, merged, prices, midnight)
            facts = actual_orders(x, books["frequent"], w, clock=CLOCK)
            original = actual_orders(x, books["midnight"], w)
            emit(f, w, x, d, p, scores, facts, original)
            base = np.isin(x["tick"], TICKS)
            masks = {
                "all": np.ones(len(p), bool),
                "approved": scores[3],
                "top2": scores[1] <= 2,
                "signal": facts[0],
                "bought": facts[1],
                "added": ~base,
                "added_signals": ~base & facts[0],
                "midnight": base,
                "reference_signals": original[0],
                "reference_bought": original[1],
            }
            info = arrays(d, p, facts[0], facts[2], facts[3])
            info.update(early=x["early"], base_cash=original[2], base_pnl=original[3])
            sets.append({**info, **masks})
            cov = c["coverage"][np.array(CLOCK) // STEP]
            coverage.extend((cov >= 2).sum(1).tolist())
            names.update(x["names"][x["asset"]].tolist())
            active.update(x["names"][(cov >= 2).any(0)].tolist())
            listed.update(x["names"][(cov > 0).any(0)].tolist())
    totals = {k: b.totals() for k, b in books.items()}
    checks = {
        k: check(b, ((w, verified_marks(source, w)) for w in range(first, stop)))
        for k, b in books.items()
    }
    original = root / "payoff14" / f"result_{first}"
    locked = json.loads((original / "summary.json").read_bytes())
    verify_comparator(
        totals["midnight"],
        books["midnight"].curve,
        locked["accounts"]["payoff"],
        read_npz(original / "equity.npz")["payoff"],
    )

    def summarize(data, key):
        # The same market panel has distinct funding decisions in each account.
        if key.startswith("reference"):
            data = {
                **data,
                "signal": data["reference_signals"],
                "reserve": data["base_cash"],
                "settled": data["base_pnl"],
            }
        return subset_quality(data, data[key])

    labels = (
        "all",
        "approved",
        "top2",
        "signal",
        "bought",
        "added",
        "added_signals",
        "midnight",
        "reference_signals",
        "reference_bought",
    )
    for w, s in enumerate(sets, first):
        for k in labels:
            quality.append({"week": monday(w), "set": k, **summarize(s, k)})
    combined = {k: np.concatenate([s[k] for s in sets]) for k in sets[0]}
    metrics = {k: summarize(combined, k) for k in labels}
    for group, policy in (("signal", "frequent"), ("reference_signals", "midnight")):
        if abs(metrics[group].get("settled_pnl", 0.0) - totals[policy]["pnl"]) > 1e-7:
            raise ValueError("bad cash reconciliation")
    result = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": monday(stop),
        "primary": "frequent",
        "accounts": totals,
        "checks": checks,
        "quality": metrics,
        "coverage": {
            "ticks": len(coverage),
            "forecasts": len(combined["p"]),
            "scored": len(combined["p"]),
            "eligible_symbols": len(names),
            "present": len(listed),
            "liquid_symbols": len(active),
            "liquid": sum(coverage),
            "minimum_liquid": min(coverage),
            "maximum_liquid": max(coverage),
            "median_liquid": float(np.median(coverage)),
        },
    }
    if stop - first >= 10:
        result["paired"] = paired(
            *[[t["return"] for t in book.weeks] for book in books.values()]
        )
    safe_npz(out / "equity.npz", **{k: b.curve for k, b in books.items()})
    for field in ("orders", "trades", "weeks", "fills"):
        table(
            out / (field + ".csv"),
            [{"policy": k, **r} for k, b in books.items() for r in getattr(b, field)],
        )
    table(out / "quality.csv", quality)
    write(out / "summary.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=("standard", "transfer"), required=True)
    args = cli.parse_args()
    reader = verified(args.root, args.series)
    for a, b in [(ACTIVE.start, ACTIVE.stop)] if args.series == "transfer" else SPANS:
        details = account(args.root, a, b, reader)
        print(a, details["accounts"]["frequent"], flush=True)

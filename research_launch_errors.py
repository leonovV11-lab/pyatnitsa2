"""Post-protocol accounting of V14, V15 and V17 signal errors. No ranking or fitting.

Run python research_launch_errors.py ROOT. CSV inputs and outputs are relative to
payoff14, clock15 or capture17/result_{first}. For each original reserve B, replace the fill estimate
by the fill, then conditional probability by the sign, then the corresponding
amount by realized PnL. This telescoping identity is order dependent. It is
descriptive, not a decomposition into independent causal effects.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import date, timedelta
from math import fsum, isclose, isfinite
from pathlib import Path

TERMS = ("estimate", "fill", "win_probability", "gain_size", "loss_size")
CASH = (*TERMS, "settled", "at_label_rate", "size_effect")


def equal(a, b):
    if not isclose(a, b, rel_tol=1e-11, abs_tol=1e-8):
        raise ValueError(f"cash or probability mismatch {a} vs {b}")


def effects(row):
    b, f, p, g, l, attempt, expected, y, net = (
        float(row[k])
        for k in (
            "reserved",
            "p_fill",
            "p_win_if_filled",
            "mean_gain",
            "mean_loss",
            "p_positive",
            "expected_net",
            "pnl",
            "net",
        )
    )
    buy, signal = int(row["bought"]), int(row["signal"])
    if "entry_cap" in row:
        cap = float(row["entry_cap"])
        if not isfinite(cap) or cap < 0:
            raise ValueError("invalid model volume")
        model = int(cap > 0)
        if "filled_model" in row:
            equal(model, int(row["filled_model"]))
    else:
        model = int(row["filled_model"])
    if (
        not all(map(isfinite, (b, f, p, g, l, attempt, expected, y, net)))
        or min(f, p, l, attempt) < 0
        or max(f, p, l, attempt) > 1
        or g < 0
        or b <= 0
        or y < -b - 1e-7
        or net < -1 - 1e-12
        or buy not in (0, 1)
        or model not in (0, 1)
        or signal != 1
        or (not buy and y != 0)
        or (not model and (net != 0 or buy))
    ):
        raise ValueError("invalid forecast or outcome")
    before = p * g - (1 - p) * l
    equal(attempt, f * p)
    equal(expected, f * before)
    win = int(y > 0)
    parts = {
        "estimate": b * expected,
        "fill": b * (buy - f) * before,
        "win_probability": b * (win - buy * p) * (g + l),
        "gain_size": (y - b * g) if win else 0.0,
        "loss_size": (y + b * l) if buy and not win else 0.0,
        "settled": y,
        # A separate comparison against the normalized target. Do not add
        # this a second time to the execution, probability or amount bridge.
        "at_label_rate": b * net,
        "size_effect": y - b * net,
        "p_fill": f,
        "p_positive": attempt,
        "p_win_if_filled": p,
        "bought": buy,
        "win": win,
        "reserved": b,
    }
    parts["bridge_error"] = fsum(parts[k] for k in TERMS) - y
    equal(parts["bridge_error"], 0.0)
    return parts


def aggregate(rows):
    totals = {k: fsum(r[k] for r in rows) for k in CASH}
    n = len(rows)
    filled = [r for r in rows if r["bought"]]
    wins = sum(r["win"] for r in rows)
    error = fsum(totals[k] for k in TERMS) - totals["settled"]
    equal(error, 0.0)
    equal(totals["at_label_rate"] + totals["size_effect"], totals["settled"])
    return {
        "signals": n,
        "purchases": len(filled),
        "wins": wins,
        "p_fill_signal": fsum(r["p_fill"] for r in rows) / n if n else None,
        "fills_signal": len(filled) / n if n else None,
        "p_positive_signal": fsum(r["p_positive"] for r in rows) / n if n else None,
        "wins_signal": wins / n if n else None,
        "p_win_bought": fsum(r["p_win_if_filled"] for r in filled) / len(filled)
        if filled
        else None,
        "wins_bought": wins / len(filled) if filled else None,
        **totals,
        "bridge_error": error,
    }


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def analyse(path: Path):
    summary = json.loads((path / "summary.json").read_bytes())
    policy = summary["primary"]
    account = summary["accounts"][policy]

    def items(file):
        with (path / file).open(encoding="utf8", newline="") as f:
            return [r for r in csv.DictReader(f) if r["policy"] == policy]

    orders = items("orders.csv")
    trades = items("trades.csv")
    weeks = items("weeks.csv")

    def keys(rows):
        d = {(r["signal"], r["asset"]): r for r in rows}
        if len(d) != len(rows):
            raise ValueError("repeated order or trade")
        return d

    open_orders = keys(orders)
    bought = keys(trades)
    details = []
    grouped = defaultdict(list)
    count = 0
    with gzip.open(path / "forecasts.csv.gz", "rt", encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            count += 1
            if r["signal"] == "0":
                if int(r["bought"]) or float(r["reserved"]) or float(r["pnl"]):
                    raise ValueError("cash moved without a signal")
                continue
            key = (r["time_msk"], r["asset"])
            d = effects(r)
            order = open_orders.pop(key)
            equal(float(order["budget"]), d["reserved"])
            if bool(d["bought"]) != (order["status"] == "bought"):
                raise ValueError("misclassified purchase")
            if d["bought"]:
                equal(float(bought.pop(key)["pnl"]), d["settled"])
            stamp = date.fromisoformat(key[0][:10])
            week = (stamp - timedelta(days=stamp.weekday())).isoformat()
            grouped[week].append(d)
            details.append({"week": week, "time_msk": key[0], "asset": key[1], **d})
    if open_orders or bought or count != summary["coverage"]["forecasts"]:
        raise ValueError("unmatched forecasts and executions")
    total = aggregate(details)
    equal(total["estimate"], summary["quality"]["signal"].get("expected_reserved", 0.0))
    equal(total["settled"], account["pnl"])
    equal(total["signals"], account["signals"])
    equal(total["purchases"], account["trades"])
    equal(total["wins"], account["winning_trades"])
    by_week = []
    for row in weeks:
        week = row["week"]
        values = aggregate(grouped.pop(week, []))
        equal(values["settled"], float(row["end"]) - float(row["begin"]))
        equal(values["purchases"], int(row["purchases"]))
        equal(values["signals"], int(row["signals"]))
        by_week.append({"week": week, **values})
    if grouped or len(by_week) != account["weeks"]:
        raise ValueError("unmatched week")
    if details:
        save(path / "errors.csv", details)
    save(path / "errors_by_week.csv", by_week)
    (path / "errors.json").write_text(
        json.dumps(total, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
    return total


def spans_for(version, series):
    if version not in (14, 15, 17) or series not in ("both", "standard", "transfer"):
        raise ValueError("unknown forecast error study")
    spans = (
        [] if series == "transfer" else ([52, 100] if version == 17 else [0, 52, 100])
    )
    if series != "standard":
        spans.append(-105 if version == 17 else -43)
    return spans


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--version", type=int, choices=(14, 15, 17), default=14)
    cli.add_argument(
        "--series", choices=("standard", "transfer", "both"), default="both"
    )
    args = cli.parse_args()
    folder = args.root / {14: "payoff14", 15: "clock15", 17: "capture17"}[args.version]
    for w in spans_for(args.version, args.series):
        a = analyse(folder / f"result_{w}")
        print(w, {k: round(a[k], 2) for k in CASH})

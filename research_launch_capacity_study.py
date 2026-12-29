"""Primary V13 portfolio and two fixed-intent volume-constrained controls.

python research_launch_capacity_study.py ROOT --first 0 --stop 52
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_launch_capacity import paths
from research_launch_capacity_account import Account, check
from research_launch_capacity_fit import checked, join, read_prediction
from research_launch_cash_fit import location
from research_launch_check_capacity import attempt
from research_launch_horizon import TICKS
from research_launch_horizon_model import digest, get
from research_launch_horizon_study import rank, score
from research_launch_panel import (
    WEEK,
    load_week,
    mark_data,
    monday,
    safe_npz,
    stamp,
    weekfile,
)
from research_launch_paths import REASONS
from research_launch_study import compressed, signal_flags, table
from research_launch_tail import write
from research_launch_tapes import windows

SPANS = ((0, 52), (52, 100), (100, 103))
CASES = ("capacity", "fixed8", "fixed12")
REF = ("p_up", "q10", "q50", "q90", "change24")


def intent(rows, orders, w):
    """Match exactly the signal time and symbol. Do not use outcomes for reservation."""
    limit = np.zeros(len(rows["tick"]))
    lookup = {
        (int(t), str(rows["names"][j])): i
        for i, (t, j) in enumerate(zip(rows["tick"], rows["asset"], strict=True))
    }
    if len(lookup) != len(limit):
        raise ValueError("nonunique panel")
    schedule = defaultdict(list)
    for o in orders:
        t = o["tick"] - w * WEEK
        i = lookup.get((t, o["asset"]))
        if (
            i is None
            or limit[i]
            or rows["reference"][i] != o["reference"]
            or not np.isfinite(o["budget"])
            or o["budget"] <= 0
        ):
            raise ValueError("incorrect reference, duplicate or missing order")
        limit[i] = o["budget"]
        schedule[t].append(i)
    return dict(schedule), limit


def reference_rows(orders):
    return [(o["asset"], o["tick"], 300) for o in orders]


def daily_labels(orders, data, names, w):
    """Apply the prior 24h/trailing exit to the new costs and capacity limits."""
    x = {
        "tick": np.array([o["tick"] - w * WEEK for o in orders], int),
        "asset": np.array([list(names).index(o["asset"]) for o in orders], int),
        "reference": np.array([o["reference"] for o in orders]),
        "turnover": np.array([o["turnover"] for o in orders]),
        "names": names,
    }
    if not orders:
        return x
    a = np.stack([data[k] for k in reference_rows(orders)], axis=1)
    amounts = np.array([o["budget"] for o in orders])
    d = paths(a, x["reference"], amounts, daily=True)
    for j, r in enumerate(orders):
        truth = attempt(a[:, j], r["reference"], r["budget"], daily=True)
        for k, v in truth.items():
            if not np.isclose(v, d[k][j], rtol=1e-12, atol=1e-12):
                raise ValueError("daily labels differ from scalar replay")
    return {**x, **d}


def historical_orders(path, policy, first, stop):
    orders = defaultdict(list)
    with (path / "orders.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["policy"] != policy:
                continue
            t = int(row["tick"])
            if not first * WEEK <= t < stop * WEEK or row["signal"] != stamp(0, t):
                raise ValueError("unmatched clock")
            orders[t // WEEK].append(
                {
                    "tick": t,
                    "asset": row["asset"],
                    "reference": float(row["reference"]),
                    "budget": float(row["budget"]),
                }
            )
    summary = json.loads((path / "summary.json").read_bytes())
    if sum(map(len, orders.values())) != summary["accounts"][policy]["signals"]:
        raise ValueError("missing historical orders")
    return orders


def references(folder, first, stop):
    """V8 24h direction/price interval, shown only for comparison after training."""
    dates = {stamp(w, t) for w in range(first, stop) for t in TICKS}
    result = {}
    with gzip.open(folder / "forecasts.csv.gz", "rt", encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["time_msk"] not in dates:
                continue
            key = (row["time_msk"], row["asset"])
            if key in result:
                raise ValueError("duplicate reference")
            result[key] = [row[k] for k in REF]
    return result


def export(f, w, x, data, p, selection, account, flags, ref):
    _, number, value, approved = selection
    dates = {t: stamp(w, t) for t in TICKS}
    orders = {(o["signal"], o["asset"]): o for o in account.orders}
    outcomes = {o["id"]: o["pnl"] for o in account.trades}
    for j, t in enumerate(x["tick"]):
        pair = dates[int(t)], str(x["names"][x["asset"][j]])
        o = orders.get(pair)
        pnl = outcomes.get(o["id"], 0.0) if o else 0.0
        f.writerow(
            [
                *pair,
                x["reference"][j],
                x["turnover"][j],
                *p[j],
                number[j],
                value[j],
                int(approved[j]),
                int(flags["signal"][j]),
                int(flags["bought"][j]),
                1,
                int(x["early"][j]),
                data["budget"][j],
                x["net"][j],
                data["entry_cap"][j],
                data["entry_price"][j],
                REASONS[data["why"][j]],
                data["unfilled"][j],
                o["budget"] if o else 0.0,
                o.get("cost", 0.0) if o else 0.0,
                pnl,
                pnl / o["budget"] if o else "",
                *ref.pop(pair),
            ]
        )


def replay_prior8(book, root, first, stop, orders):
    """Share the exact same historical intent timestamps, including the unfilled ones."""
    source = location(root, first)
    all_orders = [o for week in orders.values() for o in week]
    tape = windows(root, reference_rows(all_orders))
    for w in range(first, stop):
        panel = load_week(source, w)
        _, ceiling = intent(panel, orders[w], w)
        matches = {
            (stamp(w, panel["tick"][j]), panel["names"][panel["asset"][j]]): j
            for j in np.flatnonzero(ceiling)
        }
        for o in orders[w]:
            j = matches[(stamp(0, o["tick"]), o["asset"])]
            o["turnover"] = float(panel["turnover"][j])
        x = daily_labels(orders[w], tape, panel["names"], w)
        schedule, x["ceiling"] = intent(x, orders[w], w)
        book.advance(w, x, mark_data(source, w), schedule)
    return len(all_orders)


def study(root: Path, first: int, stop: int):
    if (first, stop) not in SPANS:
        raise ValueError("outside predeclared weeks")
    base = root / "capacity13"
    h = root / "horizon12"
    source = location(root, first)
    out = base / f"result_{first}"
    out.mkdir(exist_ok=True)
    old = root / {0: "combined_a", 52: "combined_b", 100: "extra8/result"}[first]
    prior = historical_orders(old, "all", first, stop)
    intents = historical_orders(h / f"result_{first}", "week", first, stop)
    books = {k: Account(first, stop) for k in CASES}
    hmeta = h / "panel" / "manifest_-16_103.json"
    hpins = json.loads(hmeta.read_bytes())
    estimates = json.loads((base / "fit" / "manifest.json").read_bytes())
    panel = base / "panel"
    pins = panel / hmeta.name
    if digest(pins) != estimates["panels"]:
        raise ValueError("execution assumptions changed")
    cpins = json.loads(pins.read_bytes())
    n8 = replay_prior8(books["fixed8"], root, first, stop, prior)
    refs = references(old, first, stop)
    print("controls", first, n8, len(refs), flush=True)
    all_data = []
    quality = []
    assets = set()
    with compressed(out / "forecasts.csv.gz") as file:
        file.writerow(
            [
                "time_msk",
                "asset",
                "price",
                "hourly_usdt",
                "p_early",
                "p_positive",
                "expected_net",
                "relative",
                "rank",
                "expected_usdt",
                "approved",
                "signal",
                "bought",
                "scored",
                "early",
                "model_budget",
                "net",
                "entry_cap",
                "entry_price",
                "exit_trigger",
                "unsold_model_units",
                "reserved",
                "filled_usdt",
                "pnl",
                "actual_per_reserve",
                *("v8_" + k for k in REF),
            ]
        )
        for w in range(first, stop):
            path = weekfile(w)
            if (
                cpins[path].get("inputs", hpins[path]["sha256"])
                != hpins[path]["sha256"]
            ):
                raise ValueError("changed upstream sample")
            rows = get(h / "panel", w, hpins)
            d = checked(panel, w, cpins)
            x = join(rows, d)
            p = read_prediction(base / "fit" / path, x, estimates["sha256"])
            selection = rank(x, p[:, 2], False)
            actual = {**x, **d}
            fixed, limit = intent(x, intents[w], w)
            prices = mark_data(source, w)
            case = books["capacity"]
            case.advance(w, actual, prices, selection[0])
            books["fixed12"].advance(w, {**actual, "ceiling": limit}, prices, fixed)
            if any(
                b.weeks[-1]["positions"] or b.weeks[-1]["signals"] > 10
                for b in (case, books["fixed12"])
            ):
                raise ValueError("unexpected capacity or horizon")
            signal, bought = signal_flags(case, w, x, x["names"])
            if (
                signal.sum() != case.weeks[-1]["signals"]
                or bought.sum() != case.weeks[-1]["purchases"]
            ):
                raise ValueError("inconsistent signals")
            flags = {
                "all": np.ones(len(p), bool),
                "top2": selection[1] <= 2,
                "approved": selection[3],
                "signal": signal,
                "bought": bought,
            }
            export(file, w, x, d, p, selection, case, flags, refs)
            for name, flag in flags.items():
                quality.append(
                    {
                        "week": monday(w),
                        "set": name,
                        **score(x["early"], x["net"], p, flag),
                    }
                )
            all_data.append({"early": x["early"], "net": x["net"], "pred": p, **flags})
            assets.update(x["names"][x["asset"]].tolist())
    if refs:
        raise ValueError("extra reference rows")
    values = {k: np.concatenate([d[k] for d in all_data]) for k in all_data[0]}
    scores = {
        k: score(values["early"], values["net"], values["pred"], values[k])
        for k in ("all", "top2", "approved", "signal", "bought")
    }
    totals = {k: b.totals() for k, b in books.items()}
    checks = {
        k: check(b, ((w, mark_data(source, w)) for w in range(first, stop)))
        for k, b in books.items()
    }
    compare = json.loads((h / f"result_{first}" / "summary.json").read_bytes())[
        "coverage"
    ]
    if compare["forecasts"] != scores["all"]["n"] or compare["eligible_symbols"] != len(
        assets
    ):
        raise ValueError("coverage mismatch")
    report = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": monday(stop),
        "primary": "capacity",
        "accounts": totals,
        "checks": checks,
        "quality": scores,
        "coverage": compare,
        "original_orders": {
            "fixed8": n8,
            "fixed12": sum(len(r) for r in intents.values()),
        },
    }
    for field in ("orders", "trades", "fills", "weeks"):
        table(
            out / (field + ".csv"),
            [{"policy": k, **r} for k, b in books.items() for r in getattr(b, field)],
        )
    safe_npz(out / "equity.npz", **{k: b.curve for k, b in books.items()})
    table(out / "quality.csv", quality)
    write(out / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    args = parser.parse_args()
    study(args.root, args.first, args.stop)

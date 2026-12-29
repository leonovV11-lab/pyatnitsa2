"""Portfolio test for a predeclared +4% close and aligned training hours.

python research_launch_capture_study.py ROOT --series standard
python research_launch_capture_study.py ROOT --series H
"""

from __future__ import annotations

import argparse
import csv
import json
from math import floor, fsum, isclose, isfinite
from pathlib import Path

import numpy as np

from research_launch_attribution import analyze
from research_launch_capacity_account import SCALE, Account, check
from research_launch_capacity_fit import view_key
from research_launch_capture import SPANS
from research_launch_capture_fit import verified
from research_launch_clock import CLOCK
from research_launch_clock_study import verify_comparator
from research_launch_horizon import CUT
from research_launch_horizon_study import rank
from research_launch_metrics import paired
from research_launch_panel import monday, read_npz, safe_npz, stamp
from research_launch_paths import BUY, EPS, GAP, LIMIT, REASONS, SELL, STOP, TAKE
from research_launch_payoff import FIELDS
from research_launch_payoff_study import actual_orders, arrays, diagnosis
from research_launch_selection_replay import inputs
from research_launch_study import compressed, table
from research_launch_tail import write

POLICIES = ("capture", "dense", "earlier", "frequent")
BASEFORECAST = ("earlier", "frequent")
CAPPED = ("capture", "earlier")
OUTCOME = ("signal", "bought", "reserved", "pnl")


def settle(d, i, units):
    """Hold the purchase fixed. Only executed sales release their rounded cash."""
    rem = round(units * SCALE)
    if rem <= 0 or abs(rem / SCALE - units) > 1e-11:
        raise ValueError("invalid initial units")
    parts = []
    if d["sale_cap"][i].shape != (6,) or d["sale_price"][i].shape != (6,):
        raise ValueError("need six scheduled sale candles")
    for cap, price in zip(d["sale_cap"][i], d["sale_price"][i], strict=True):
        if (
            not isfinite(price + cap)
            or cap < 0
            or price < 0
            or (cap > 0 and price == 0)
        ):
            raise ValueError("invalid exit input")
        qty = min(rem, floor(cap * SCALE))
        if qty:
            parts.append(qty / SCALE * price)
            rem -= qty
    return fsum(parts) * SELL, len(parts), rem / SCALE


def frozen_purchase(t, i, d, revised, early):
    """Diagnostic only. These are V16 purchases, never entry choices for V17."""
    paid, units, price = map(float, (t["cost"], t["units"], t["buy"]))
    old, n, tail = settle(d, i, units)
    new, k, left = settle(revised, i, units)
    if (
        not isclose(price, d["entry_price"][i], abs_tol=1e-10)
        or not isclose(price, revised["entry_price"][i], abs_tol=1e-10)
        or not isclose(paid, price * units * BUY, abs_tol=1e-8)
        or not isclose(old - paid, float(t["pnl"]), abs_tol=1e-8)
        or t["why"] != REASONS[d["why"][i]]
    ):
        raise ValueError("frozen purchase or exit does not reconcile")
    return {
        "signal": t["signal"],
        "asset": t["asset"],
        "units": units,
        "cost": paid,
        "early": int(early),
        "exit": t["why"],
        "target": int(revised["why"][i] == TAKE),
        "earlier": int(revised["due"][i] < d["due"][i]),
        "due": int(d["due"][i]),
        "revised_due": int(revised["due"][i]),
        "sales": n,
        "revised_sales": k,
        "unsold": tail,
        "revised_unsold": left,
        "old_pnl": old - paid,
        "revised_pnl": new - paid,
        "delta": new - old,
    }


def fixed_effect(rows):
    return {
        "purchases": len(rows),
        "hits": sum(r["target"] for r in rows),
        "advanced": sum(r["earlier"] for r in rows),
        "better": sum(r["delta"] > 1e-9 for r in rows),
        "worse": sum(r["delta"] < -1e-9 for r in rows),
        "wins": sum(r["old_pnl"] > 0 for r in rows),
        "revised_wins": sum(r["revised_pnl"] > 0 for r in rows),
        **{
            k: fsum(float(r[k]) for r in rows)
            for k in ("old_pnl", "revised_pnl", "delta")
        },
        **{
            k + "_delta": fsum(r["delta"] for r in rows if r["exit"] == k)
            for k in ("stop", "time", "gap")
        },
    }


def evidence(x, snapshot, alt):
    """Recover the first observable exit from marks separate from the label path."""
    indices = np.searchsorted(snapshot["ids"], x["asset"])
    np.testing.assert_array_equal(snapshot["ids"][indices], x["asset"])
    rows = []
    for i, t in enumerate(x["tick"]):
        price = float(alt["entry_price"][i])
        due = int(alt["due"][i])
        if not price:
            if due:
                raise ValueError("exit without an entry")
            rows.append(("", "", ""))
            continue
        last = int(t) + due - 2
        if due < 3 or last >= CUT:
            raise ValueError("unobservable exit")
        history = snapshot["marks"][int(t) + 1 : last, indices[i]]
        level = snapshot["marks"][last, indices[i]]
        lo, hi = price * (0.975 + EPS), price * (1.04 - EPS)
        if len(history):
            low, high = float(history.min()), float(history.max())
            if not (lo < low <= high < hi):
                raise ValueError("earlier threshold or price gap was missed")
        else:
            low = high = ""
        if not np.isfinite(level) or level <= 0:
            expected = GAP
        elif level <= lo:
            expected = STOP
        elif level >= hi:
            expected = TAKE
        elif last == CUT - 1:
            expected = LIMIT
        else:
            raise ValueError("premature exit or intrabar-only signal")
        if int(alt["why"][i]) != expected:
            raise ValueError("wrong exit condition")
        rows.append((level if expected != GAP else "", low, high))
    return rows


def header():
    names = [
        "time_msk",
        "asset",
        "price",
        "hourly_usdt",
        "scored",
        "early",
        "model_budget",
        "entry_price",
        "entry_cap",
        "net",
        "exit_trigger",
        "due",
        "old_net",
        "old_exit_trigger",
        "old_due",
        "trigger_close",
        "previous_min_close",
        "previous_max_close",
    ]
    for key in POLICIES:
        prefix = "" if key == "capture" else key + "_"
        if key != "earlier":
            names.extend(prefix + k for k in (*FIELDS, "rank", "approved"))
        names.extend(prefix + k for k in OUTCOME)
    return names


def emit(writer, w, x, d, alt, models, plans, facts, pending, held, proof):
    stamps = {t: stamp(w, t) for t in CLOCK}
    for i, t in enumerate(x["tick"]):
        dt, name = stamps[t], str(x["names"][x["asset"][i]])
        row = [
            dt,
            name,
            x["reference"][i],
            x["turnover"][i],
            1,
            int(x["early"][i]),
            d["budget"][i],
            d["entry_price"][i],
            d["entry_cap"][i],
            alt["net"][i],
            REASONS[alt["why"][i]],
            alt["due"][i],
            d["net"][i],
            REASONS[d["why"][i]],
            d["due"][i],
            *proof[i],
        ]
        key = (dt, name)
        if key in pending:
            held.append(frozen_purchase(pending.pop(key), i, d, alt, x["early"][i]))
        for suffix in POLICIES:
            if suffix != "earlier":
                row.extend(models[suffix][i])
                row.extend((plans[suffix][1][i], int(plans[suffix][3][i])))
            signal, bought, cash, pnl = facts[suffix]
            row.extend((int(signal[i]), int(bought[i]), cash[i], pnl[i]))
        writer.writerow(row)


def stats(sample):
    data = {k: np.concatenate([s[k] for s in sample]) for k in sample[0]}
    return {
        key: diagnosis(data, mask)
        for key, mask in {
            "all": np.ones_like(data["signal"], dtype=bool),
            "approved": data["p"][:, 5] > 0,
            "signal": data["signal"],
            "bought": data["bought"],
        }.items()
    }


def difference(a, b):
    return paired([w["return"] for w in a.weeks], [w["return"] for w in b.weeks])


def study(root, series, first, stop):
    if (first, stop) not in SPANS[series]:
        raise ValueError("unregistered interval")
    get = verified(root, series)
    base, marks = inputs(root, first)
    locked = root / "selection16" / f"result_{first}"
    report = json.loads((locked / "summary.json").read_bytes())
    with (locked / "trades.csv").open(encoding="utf8", newline="") as f:
        pending = {
            (r["signal"], r["asset"]): r
            for r in csv.DictReader(f)
            if r["policy"] == "regime"
        }
    held = []
    out = root / "capture17" / f"result_{first}"
    out.mkdir(parents=True, exist_ok=True)
    books = {k: Account(first, stop) for k in POLICIES}
    parts = {k: [] for k in POLICIES}
    n = 0
    with compressed(out / "forecasts.csv.gz") as writer:
        writer.writerow(header())
        for w in range(first, stop):
            x, d, _, alt, new = get(w)
            old, support, _, prior = base(w)
            if view_key(x) != view_key(old):
                raise ValueError("comparator rows changed")
            np.testing.assert_array_equal(support["net"], d["net"])
            models = {**new, **{k: prior for k in BASEFORECAST}}
            # Schedules are sealed before any broker sees this week's outcomes.
            public = {k: x[k] for k in ("asset", "tick", "turnover", "names")}
            plans = {k: rank(public, models[k][:, 5], False) for k in POLICIES}
            snapshot = marks(w)
            facts = {}
            for key, b in books.items():
                labels = alt if key in CAPPED else d
                b.advance(w, {**x, **labels}, snapshot, plans[key][0])
                events = actual_orders(x, b, w, clock=CLOCK)
                if (events[0] & ~plans[key][3]).any():
                    raise ValueError("unapproved attempt")
                facts[key] = events
                sample = arrays(labels, models[key], events[0], events[2], events[3])
                sample["bought"] = events[1]
                parts[key].append(sample)
            emit(
                writer,
                w,
                x,
                d,
                alt,
                models,
                plans,
                facts,
                pending,
                held,
                evidence(x, snapshot, alt),
            )
            n += len(x["tick"])
    totals = {k: b.totals() for k, b in books.items()}
    audit = {
        k: check(b, ((w, marks(w)) for w in range(first, stop)))
        for k, b in books.items()
    }
    verify_comparator(
        totals["frequent"],
        books["frequent"].curve,
        report["accounts"]["frequent"],
        read_npz(locked / "equity.npz")["frequent"],
    )
    same = report["accounts"]["regime"]
    if (
        pending
        or len(held) != same["trades"]
        or not isclose(fsum(r["old_pnl"] for r in held), same["pnl"], abs_tol=1e-7)
        or n != report["coverage"]["forecasts"]
    ):
        raise ValueError("coverage or locked V16 purchases differ")
    metrics = {k: stats(s) for k, s in parts.items()}
    for k, acc in totals.items():
        sig = metrics[k]["signal"]
        if (
            sig["n"] != acc["signals"]
            or abs(sig.get("settled_pnl", 0) - acc["pnl"]) > 1e-7
        ):
            raise ValueError("bad cash reconciliation")
    result = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": monday(stop),
        "primary": "capture",
        "accounts": totals,
        "checks": audit,
        "coverage": report["coverage"],
        "quality": metrics["capture"],
        "by_rule": metrics,
        "fixed": fixed_effect(held),
    }
    if stop - first >= 10:
        result["paired"] = {
            k + "_minus_" + m: difference(books[k], books[m])
            for k, m in (
                ("earlier", "frequent"),
                ("dense", "frequent"),
                ("capture", "frequent"),
                ("capture", "dense"),
                ("capture", "earlier"),
            )
        }
    if held:
        table(out / "fixed.csv", held)
    safe_npz(out / "equity.npz", **{k: b.curve for k, b in books.items()})
    for field in ("orders", "trades", "weeks", "fills"):
        table(
            out / (field + ".csv"),
            [{"policy": k, **r} for k, b in books.items() for r in getattr(b, field)],
        )
    write(out / "summary.json", result)
    write(out / "attribution.json", analyze(out))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--series", choices=tuple(SPANS), required=True)
    args = cli.parse_args()
    for a, b in SPANS[args.series]:
        result = study(args.root, args.series, a, b)
        for k, r in result["accounts"].items():
            print(
                a, k, r["signals"], r["trades"], r["target_weeks"], r["pnl"], flush=True
            )

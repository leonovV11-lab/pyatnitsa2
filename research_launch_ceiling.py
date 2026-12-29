"""Ex-post diagnostic ceilings. No future values are fed to training or ranking.

python research_launch_ceiling.py ROOT --version 12
python research_launch_ceiling.py ROOT --version 13
python research_launch_ceiling.py ROOT --version 14
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from math import fsum
from pathlib import Path

import numpy as np

from research_launch_capacity_account import SCALE
from research_launch_capacity_fit import checked
from research_launch_cash_fit import location
from research_launch_horizon_study import dataset
from research_launch_metrics import paired
from research_launch_model import groups
from research_launch_panel import WEEK, stamp, weekfile
from research_launch_paths import BUY, SELL
from research_launch_study import table
from research_launch_tail import write
from research_launch_transfer import verified_marks


def best_prefix(entry, quantity, prices, capacity):
    """Maximum net proceeds over any purchased size up to the stated ceiling.

    The simulator sells in time order. Between successive cumulative sale
    quantities the result is linear. Its maximum is at zero, a breakpoint
    or the last affordable quantity. Leftovers have no cash value.
    """
    if (
        prices.shape != capacity.shape
        or prices.shape != (len(entry), 6)
        or quantity.shape != entry.shape
    ):
        raise ValueError("mismatched executions")
    profit = np.zeros_like(entry, dtype=float)
    best = profit.copy()
    left = quantity.astype(float, copy=True)
    for k in range(6):
        step = np.minimum(left, np.floor(capacity[:, k] * SCALE) / SCALE)
        profit += step * (prices[:, k] * SELL - entry * BUY)
        left -= step
        best = np.maximum(best, profit)
    return best


def two(profits):
    return float(np.sort(profits)[-2:].sum())


def bounds(x, d, opening, peak, allowed):
    """Loose upper bound even if earlier gains enlarge all future tickets.

    Drop cash competition, minimum order, cooldown and duplicate restrictions.
    Before sizing the next pair add the two largest *possible* mark gains
    of the previous group to an optimistic upper bound on NAV. This mark
    bound can be attained at different times and on different names than
    the two best final gains. This is deliberately favorable.
    """
    if opening <= 0 or not np.isfinite(peak).all() or len(peak) != len(allowed):
        raise ValueError("invalid bound inputs")
    nav = opening
    final = 0.0
    for section in groups(x["tick"]):
        ids = np.flatnonzero(allowed[section]) + section.start
        if not len(ids):
            continue
        cap = np.minimum(0.1 * nav, 0.001 * x["turnover"][ids])
        if d is None:
            ok = x["entry"][ids] >= 0
            price = np.where(ok, x["in_price"][ids], 1.0)
            max_qty = np.where(ok, cap / (price * BUY), 0.0)
            hi = np.maximum(peak[ids], x["out_price"][ids])
            gains = cap * np.maximum(x["net"][ids], 0.0)
        else:
            price = d["entry_price"][ids]
            max_qty = np.minimum(
                d["entry_cap"][ids], cap / (np.where(price > 0, price, 1.0) * BUY)
            )
            sales = d["sale_price"][ids]
            hi = np.maximum(peak[ids], sales.max(1))
            gains = best_prefix(price, max_qty, sales, d["sale_cap"][ids])
        nav += two(max_qty * np.maximum(0.0, hi * SELL - price * BUY))
        final += two(gains)
    return final


def economics(trades):
    wins = [r for r in trades if float(r["pnl"]) > 0.0]
    other = [r for r in trades if float(r["pnl"]) <= 0.0]
    a, b = (fsum(float(r["cost"]) for r in group) for group in (wins, other))
    profit, loss = (fsum(float(r["pnl"]) for r in group) for group in (wins, other))
    u = profit / a if a else None
    v = -loss / b if b else None
    return {
        "spent": a + b,
        "gains": profit,
        "losses": loss,
        "weighted_net": (profit + loss) / (a + b) if a + b else None,
        "capital_won_share": a / (a + b) if a + b else None,
        "win_rate": u,
        "loss_size": v,
        "break_even_share": v / (u + v) if u and v is not None else None,
    }


def partition(folder, name):
    with (folder / "trades.csv").open(encoding="utf-8") as f:
        trades = [r for r in csv.DictReader(f) if r["policy"] == name]
    with (folder / "weeks.csv").open(encoding="utf-8") as f:
        weeks = [r for r in csv.DictReader(f) if r["policy"] == name]
    return trades, weeks


def conditional_chance(row):
    """Only a model with a separate fill estimate supplies a conditional chance."""
    if "p_win_if_filled" not in row:
        return None
    p = float(row["p_win_if_filled"])
    f = float(row["p_fill"])
    q = float(row["p_positive"])
    if not (0 <= p <= 1 and 0 <= f <= 1 and abs(f * p - q) <= 1e-12):
        raise ValueError("inconsistent conditional probability")
    return p


def cross(x, chunk):
    lookup = {(r["time_msk"], r["asset"]): r for r in chunk}
    times = {int(t): stamp(int(x["week"]), t) for t in np.unique(x["tick"])}
    matching = [
        lookup[times[int(t)], x["names"][j]]
        for t, j in zip(x["tick"], x["asset"], strict=True)
    ]
    if len(matching) != len(lookup) or len(lookup) != len(chunk):
        raise ValueError("not a unique forecast")
    attrs = {
        k: np.array([float(r[k]) for r in matching])
        for k in (
            "net",
            "rank",
            "expected_net",
            "p_positive",
            "approved",
            "signal",
            "bought",
        )
    }
    if matching and "p_win_if_filled" in matching[0]:
        attrs["conditional"] = np.asarray(
            [conditional_chance(r) for r in matching], dtype=float
        )
    return attrs


def attribution(x, attrs):
    means = []
    for s in groups(x["tick"]):
        y = attrs["net"][s]
        selected = y[attrs["rank"][s] <= 2]
        means.append((np.mean(y), np.mean(selected)))
    return np.mean(means, axis=0)


def candidate_paths(root, version, first, stop):
    if version == 16 and first == -105:
        from research_launch_selection_history import source

        folder = root / "selection16" / "archive"
        pins = json.loads((folder / "manifest.json").read_bytes())
        for w in range(first, stop):
            x, d, _ = source(folder, w, pins[weekfile(w)], "dense")
            yield w, x, d, folder
        return
    if version in (15, 16):
        from research_launch_clock import read, where

        folder = root / "clock15" / "panel"
        manifest = "transfer.json" if first == -43 else "standard.json"
        pins = json.loads((folder / manifest).read_bytes())
        for w in range(first, stop):
            x, d, _ = read(folder, w, pins[weekfile(w)])
            yield w, x, d, where(root, w)
        return
    if first == -43:
        from research_launch_transfer import fetch

        source = root / "holdout13" / "study"
        pins = json.loads((source / "manifest.json").read_bytes())
        for w in range(first, stop):
            yield (
                w,
                fetch(source, pins, w, "panel"),
                fetch(source, pins, w, "support"),
                source,
            )
        return
    panel = root / "capacity13" / "panel"
    pins = (
        json.loads((panel / "manifest_-16_103.json").read_bytes())
        if version >= 13
        else {}
    )
    for w, x, _ in dataset(root, first, stop):
        yield (
            w,
            x,
            checked(panel, w, pins) if version >= 13 else None,
            root / "finish12" / "study" if w == 103 else location(root, w),
        )


def evaluate(root: Path, version, first, stop):
    base = (
        root
        / {
            12: "horizon12",
            13: "capacity13",
            14: "payoff14",
            15: "clock15",
            16: "selection16",
        }[version]
    )
    out = base / f"result_{first}"
    name = {12: "week", 13: "capacity", 14: "payoff", 15: "frequent", 16: "regime"}[
        version
    ]
    trades, weekly = partition(out, name)
    by_week = defaultdict(list)
    for t in trades:
        by_week[int(t["tick"]) // WEEK].append(t)
    details = []
    forecast = []
    ranked = []
    paid = []
    won = []
    actual = []
    conditional = []
    attempts = []
    with gzip.open(out / "forecasts.csv.gz", "rt", encoding="utf8") as f:
        source = csv.DictReader(f)
        for w, x, d, marks in candidate_paths(root, version, first, stop):
            r = weekly[w - first]
            nav = float(r["begin"])
            tr = by_week[w]
            if (
                int(r["positions"])
                or abs(fsum(float(o["pnl"]) for o in tr) + nav - float(r["end"])) > 1e-7
            ):
                raise ValueError("requires complete weekly close")
            values = cross(x, [next(source) for _ in x["tick"]])
            np.testing.assert_allclose(
                values["net"], (x if d is None else d)["net"], rtol=0, atol=1e-12
            )
            attempts.extend(values["p_positive"][values["signal"] > 0])
            now = attributes(values)
            forecast.extend(now)
            ranked.append(attribution(x, values))
            if version == 16 and first == -105:
                from research_launch_selection_history import price_marks

                pin = json.loads((marks / "manifest.json").read_bytes())[weekfile(w)]
                prices = price_marks(marks, w, pin)
            else:
                prices = verified_marks(marks, w)
            idx = np.searchsorted(prices["ids"], x["asset"])
            np.testing.assert_array_equal(prices["ids"][idx], x["asset"])
            # Full week, including pre-entry marks, deliberately overstates buying power.
            peak = np.max(np.nan_to_num(prices["marks"], nan=0.0), axis=0)[idx]
            row = {
                "week": r["week"],
                "begin": nav,
                "actual": float(r["end"]) - nav,
                "profitable_only": fsum(max(0.0, float(o["pnl"])) for o in tr),
            }
            for layer, mask in (
                ("signals", values["signal"] > 0),
                ("approved", values["approved"] > 0),
                ("universe", np.ones(len(x["tick"]), bool)),
            ):
                row[layer] = bounds(x, d, nav, peak, mask)
                row[layer + "_fresh"] = bounds(x, d, 1000.0, peak, mask)
            if (
                row["profitable_only"] > row["signals"] + 1e-6
                or row["signals"] > row["approved"] + 1e-6
                or row["approved"] > row["universe"] + 1e-6
            ):
                raise ValueError("inconsistent positive upper bounds")
            details.append(row)
            money = {(o["signal"], o["asset"]): o for o in tr}
            for i in np.flatnonzero(values["bought"]):
                o = money.pop((stamp(w, int(x["tick"][i])), x["names"][x["asset"][i]]))
                amount = float(o["budget" if version >= 13 else "cost"])
                paid.append(amount * values["expected_net"][i])
                won.append(float(o["pnl"]) > 0)
                actual.append(values["p_positive"][i])
                if "conditional" in values:
                    conditional.append(values["conditional"][i])
            if money:
                raise ValueError("unmatched purchases")
        if next(source, None) is not None:
            raise ValueError("extra forecasts")
    table(out / "ceiling.csv", details)
    a = np.array(ranked)
    report = {
        "economics": economics(trades),
        "cash_expectation_on_buys": float(fsum(paid)),
        "expected_positive_on_buys": float(np.mean(actual)) if actual else None,
        "expected_if_filled_on_buys": float(np.mean(conditional))
        if conditional
        else None,
        "expected_positive_on_signals": float(np.mean(attempts)) if attempts else None,
        "observed_positive_on_signals": float(sum(won) / len(attempts))
        if attempts
        else None,
        "observed_positive_on_buys": float(np.mean(won)) if won else None,
        "weeks": len(details),
        "top2": float(np.mean(a[:, 1])),
        "background": float(np.mean(a[:, 0])),
        "forecast_count": len(forecast),
        "calibration": calibration(forecast),
    }
    if len(a) >= 10:
        report["top2_minus_background"] = paired(a[:, 1], a[:, 0])
    report["below_goal"] = {
        k: sum(
            r[k] < (0.05 * r["begin"] if not k.endswith("_fresh") else 50.0) - 1e-6
            for r in details
        )
        for k in details[0]
        if k not in ("begin", "week")
    }
    write(out / "diagnosis.json", report)
    return report


def attributes(values):
    return list(zip(values["p_positive"], values["net"] > 0, strict=True))


def calibration(records):
    if not records:
        return {}
    pred, outcome = np.array(records, float).T
    if not np.isfinite(pred).all() or np.any((pred < 0) | (pred > 1)):
        raise ValueError("invalid probabilities")
    bands = []
    cell = np.minimum(9, np.floor(pred * 10).astype(int))
    for i in range(10):
        use = cell == i
        if np.any(use):
            bands.append(
                {
                    "lower": i / 10,
                    "n": int(use.sum()),
                    "expected": float(pred[use].mean()),
                    "observed": float(outcome[use].mean()),
                }
            )
    return {"brier": float(np.mean((pred - outcome) ** 2)), "bands": bands}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--version", type=int, choices=(12, 13, 14, 15, 16), required=True
    )
    parser.add_argument(
        "--series", choices=("standard", "transfer", "both"), default="both"
    )
    args = parser.parse_args()
    cases = [(0, 52), (52, 100), (100, 103)]
    if args.version == 16:
        cases = cases[1:]
    if args.version == 12:
        cases.append((103, 104))
    if args.series == "transfer":
        cases = []
    if args.version in (14, 15) and args.series != "standard":
        cases.append((-43, -31))
    if args.version == 16 and args.series != "standard":
        cases.append((-105, -93))
    if not cases:
        parser.error("no transfer for this version")
    for first, stop in cases:
        result = evaluate(args.root, args.version, first, stop)
        print(first, result["below_goal"])

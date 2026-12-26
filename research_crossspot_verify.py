"""Independent accounting checks for a frozen all-USDT replay.

Read the observations and transactions, never call path(), stats() or portfolio().
Rebuild cash and liquidated position value from the archived minute closes.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable
from math import isclose
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from research_crossspot_data import load_asset
from research_crossspot_rebuild import IN, OUT, rebuild, record, reference_exit
from research_crossspot_selection import verify_selection
from research_crossspot_signals import DAY, END, EPOCH, MSK, START, WEEK
from research_crossspot_study import acquire
from research_pressure_study import checksums

N = (END - START) // 60


def close(x, y):
    if not isclose(float(x), float(y), rel_tol=5e-12, abs_tol=1e-12):
        raise ValueError(f"mismatch {x} {y}")


def read(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def execution(trade: dict, bars: np.ndarray) -> np.ndarray:
    """Re-derive both prices, exit timing and intervening marks with a second implementation."""
    t = int(trade["stamp"])
    a = int(trade["entry_at"])
    b = int(trade["exit_at"])
    if a != t + 60 or (a - EPOCH) % 60 or b % 60 or b <= a:
        raise ValueError("invalid execution times")
    begin = (a - EPOCH) // 60
    last = min(len(bars), (END - EPOCH) // 60)
    done = (b - EPOCH) // 60
    if not 0 <= begin < done <= last:
        raise ValueError("out of bounds")
    mid = float(bars[begin, 0])
    close(mid, trade["buy_mid"])
    if bars[begin, 6] <= 0 or not np.isfinite(mid):
        raise ValueError("inactive entry")
    due, reason, price = reference_exit(bars, begin, last)
    if (due, reason) != (done, trade["exit"]):
        raise ValueError("timing or trigger discrepancy")
    close(price, trade["sell_mid"])
    marks = bars[begin:done, 3] * OUT
    if done == last:
        marks[-1] = 0.0
    return marks


def previous_cohort(history: dict, day: int, group: int):
    blocks = [history[j, group] for j in range(day - 28, day) if (j, group) in history]
    result: dict[str, float] = {"count": sum(x[0] for x in blocks), "days": len(blocks)}
    if blocks:
        for i, name in enumerate(("mean", "p_win", "p_up"), 1):
            result[name] = fmean(x[i] / x[0] for x in blocks)
        if all(len(x) == 5 for x in blocks):
            # Equal weight per observed day, including days with few trades.
            vals = np.concatenate([np.asarray(x[4]) for x in blocks])
            weights = np.repeat(
                [1.0 / (len(blocks) * x[0]) for x in blocks], [x[0] for x in blocks]
            )
            if len(vals) != len(weights):
                raise ValueError("inconsistent distribution")
            order = np.lexsort((weights, vals))
            cumulative = np.cumsum(weights[order])
            for p in (10, 50, 90):
                result[f"q{p}"] = float(vals[order[np.argmax(cumulative >= p / 100)]])
        if len(blocks) > 1:
            vals = [x[1] / x[0] for x in blocks]
            result["se"] = stdev(vals) / len(vals) ** 0.5
            result["adjusted"] = result["mean"] - result["se"]
    return result


def review_stream(
    root: Path, holdings: dict, available: set[str], observed: list[int], load: Callable
) -> dict:
    forecasts = read(root / "forecasts.csv.gz")
    outcomes = read(root / "outcomes.csv.gz")
    summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
    models = {(int(r["day"]), int(r["group"])): r for r in read(root / "training.csv")}
    if len(models) != (END - START) // DAY * 8:
        raise ValueError("incomplete day/group matrix")
    counter = Counter()
    reasons = {name: Counter() for name in holdings}
    exports = {asset: array("d") for asset in available}
    inputs = {r["asset"]: r for r in read(root / "assets.csv")}
    if inputs.keys() != available:
        raise ValueError("wrong asset list")
    previous = (-1, "")
    near = positive = winners = available_count = 0
    for r, o in zip(forecasts, outcomes, strict=True):
        t = int(r["stamp"])
        key = (t, r["asset"])
        if (
            key <= previous
            or key != (int(o["stamp"]), o["asset"])
            or key[1] not in available
            or not START <= t < END
            or t % 60
        ):
            raise ValueError("invalid signal order or identity")
        previous = key
        exports[key[1]].extend(record(r, o))
        counter[t] += 1
        day = (t + MSK) // DAY * DAY - MSK
        group = int(r["group"])
        if not (
            float(r["turnover"]) >= 20000
            and float(r["change"]) < 0
            and float(r["peers"]) - float(r["change"]) >= 0.005
            and float(r["taker"]) >= 0.55
            and float(r["bounce"]) >= 0.0005
        ):
            raise ValueError("screening discrepancy")
        expected = (
            4 * int(float(r["breadth"]) >= 0.5)
            + 2 * int(float(r["peers"]) - float(r["change"]) >= 0.015)
            + int(float(r["taker"]) >= 0.70)
        )
        if expected != group:
            raise ValueError("group mismatch")
        model = models[day, group]
        if any(model[k] != r[k] for k in model if k not in ("day", "group")):
            raise ValueError("forecast differs from dated training table")
        accepted = (
            int(r["count"]) >= 30 and int(r["days"]) >= 20 and float(r["adjusted"]) > 0
        )
        if str(accepted) != r["accepted"]:
            raise ValueError("changed admission")
        if o["net"]:
            available_count += 1
            mid = float(o["raw_buy"])
            sale = float(o["raw_sell"])
            if (
                abs(mid / float(r["reference"]) - 1) > 0.0025 + 1e-12
                or int(o["entry_at"]) != t + 60
            ):
                raise ValueError("entry mismatch")
            net = sale * OUT / (mid * IN) - 1
            close(net, o["net"])
            close(sale / mid - 1, o["gross"])
            positive += int(sale > mid)
            winners += int(net > 0)
            near += int(0 < sale / mid - 1 < IN / OUT - 1)
        for name, ledger in holdings.items():
            state = o[name]
            reasons[name][state] += 1
            trade = ledger.get(key)
            if (trade is not None) != (state == "bought"):
                raise ValueError("purchase/status mismatch")
            if trade is not None:
                if name == "primary" and not accepted:
                    raise ValueError("unapproved purchase")
                close(trade["buy_mid"], o["raw_buy"])
                close(trade["sell_mid"], o["raw_sell"])
                close(trade["entry_at"], o["entry_at"])
                close(trade["exit_at"], o["exit_at"])
                if float(trade["cost"]) > 0.001 * float(r["turnover"]) + 1e-8:
                    raise ValueError("turnover limit exceeded")
    for name, ledger in holdings.items():
        if reasons[name] != summary["modes"][name]["reasons"] or reasons[name][
            "bought"
        ] != len(ledger):
            raise ValueError("incomplete transaction journal")
    ticks = 0
    panel = []
    for j, r in enumerate(read(root / "coverage.csv.gz")):
        t = START + 60 * j
        if (
            int(r["stamp"]) != t
            or int(r["observed"]) != observed[(t - EPOCH) // 60 - 1]
            or int(r["ideas"]) != counter[t]
            or not 0 <= int(r["ideas"]) <= int(r["comparable"]) <= int(r["observed"])
        ):
            raise ValueError("minute coverage mismatch")
        panel.append([int(r[k]) for k in ("observed", "comparable", "rising")])
        ticks += 1
    if ticks != N or counter.total() != summary["quality"]["count"]:
        raise ValueError("incomplete time axis")
    # Some pre-start decisions only become observable inside the test period.
    # Reconstruct every warm-up and evaluation outcome from the archived bars.
    samples, proof = rebuild(available, load, inputs, exports, np.asarray(panel))
    checked = 0
    for (t, g), r in models.items():
        values = previous_cohort(samples, (t + MSK) // DAY, g)
        for key, value in values.items():
            close(r[key], value)
        checked += 1
    return {
        **proof,
        "ticks": ticks,
        "ideas": counter.total(),
        "executable": available_count,
        "positive_gross": positive,
        "positive_net": winners,
        "small_moves_lost": near,
        "checked_training_groups": checked,
    }


def balances(root: Path, holdings: dict, load: Callable, marks: dict) -> dict:
    ledger = {key: tuple(np.zeros(N + 1) for _ in range(3)) for key in holdings}
    by_asset = defaultdict(list)
    for name, mode in holdings.items():
        for trade in mode.values():
            by_asset[trade["asset"]].append((name, trade))
    for asset, rows in sorted(by_asset.items()):
        bars = load(asset)
        last_sale = defaultdict(int)
        for name, p in sorted(rows, key=lambda r: int(r[1]["entry_at"])):
            cash, units, slots = ledger[name]
            a = (int(p["entry_at"]) - START) // 60
            b = (int(p["exit_at"]) - START) // 60
            if not 0 < a < b <= N or last_sale[name] > a:
                raise ValueError("invalid or simultaneous ownership")
            last_sale[name] = b
            qty = float(p["quantity"])
            if not qty > 0:
                raise ValueError("invalid size")
            debit = qty * float(p["buy_mid"]) * IN
            sale = qty * float(p["sell_mid"]) * OUT
            close(debit, p["cost"])
            close(sale - debit, p["pnl"])
            close(float(p["gross"]) - float(p["fees"]) - float(p["impact"]), p["pnl"])
            cash[a + 1] -= debit
            if b < N:
                cash[b + 1] += sale
            slots[a + 1 : b + 1] += 1
            key = (int(p["stamp"]), asset)
            marks[name][key] = execution(p, bars)
            units[a + 1 : b + 1] += qty * marks[name][key]
    result = {}
    for name, (delta, units, slots) in ledger.items():
        free = 1000.0 + np.cumsum(delta)
        nav = units + free
        with np.load(root / name / "clock.npz", allow_pickle=False) as clock:
            error = float(np.max(abs(nav - clock["nav"])))
            if (
                not np.isfinite(error)
                or error > 1e-7
                or not np.array_equal(slots, clock["active"])
                or not np.allclose(free, clock["cash"], atol=1e-7, rtol=0.0)
                or np.min(free) < -1e-7
                or max(slots) > 16
            ):
                raise ValueError("cash, exposure or NAV mismatch")
        weeks = list(read(root / name / "weeks.csv"))
        for i, r in zip(range(8), weeks, strict=True):
            a = i * (WEEK // 60)
            b = a + WEEK // 60
            close(r["start_nav"], nav[a])
            close(r["end_nav"], nav[b])
            close(r["return_pct"], 100 * (nav[b] / nav[a] - 1))
            if (
                int(r["stamp"]) != START + i * WEEK
                or str(bool(nav[b] >= 1.05 * nav[a])) != r["hit"]
            ):
                raise ValueError("weekly clock or goal mismatch")
        result[name] = {
            "end_nav": float(nav[-1]),
            "checked_purchases": len(holdings[name]),
            "marks": len(nav),
            "max_error": error,
        }
    return result


def verify(data: Path, root: Path):
    if checksums(root) != json.loads(
        (root / "hashes.json").read_text(encoding="utf-8")
    ):
        raise ValueError("result files have changed")
    names, report = acquire(data)
    results = {}
    for key in ("primary", "ungated"):
        trades = list(read(root / key / "trades.csv"))
        lookup = {(int(t["stamp"]), t["asset"]): t for t in trades}
        if len(lookup) != len(trades):
            raise ValueError("duplicate transaction")
        results[key] = lookup
    marks = {k: {} for k in results}
    return {
        "decisions": review_stream(
            root,
            results,
            set(names),
            report["coverage"]["observed"],
            lambda s: load_asset(data, s),
        ),
        "balances": balances(root, results, lambda s: load_asset(data, s), marks),
        "selection": verify_selection(root, marks=marks),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.result), indent=2, allow_nan=False))

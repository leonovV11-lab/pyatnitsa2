"""Matched V13 and V14 accounts. No new forecasts are chosen in this step.

python research_launch_payoff_study.py ROOT --first 52 --stop 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_capacity_account import Account, check
from research_launch_capacity_fit import checked, join, read_prediction
from research_launch_capacity_study import SPANS
from research_launch_cash_fit import location
from research_launch_horizon import TICKS
from research_launch_horizon_model import digest, get
from research_launch_horizon_study import rank
from research_launch_metrics import paired
from research_launch_panel import (
    STEP,
    load_week,
    monday,
    read_npz,
    safe_npz,
    stamp,
    weekfile,
)
from research_launch_paths import REASONS
from research_launch_payoff import FIELDS, predictions, source
from research_launch_study import compressed, signal_flags, table
from research_launch_tail import write
from research_launch_transfer import ACTIVE, fetch, verified_marks


def arrays(d, p, signal, reserved, pnl):
    return {
        "p": p,
        "fill": d["entry_cap"] > 0,
        "net": d["net"],
        "signal": signal,
        "reserve": reserved,
        "settled": pnl,
    }


def average(a):
    return float(np.mean(a)) if len(a) else None


def diagnosis(data, mask):
    if not np.any(mask):
        return {"n": 0}
    fill = data["fill"][mask]
    p = data["p"][mask]
    y = data["net"][mask]
    positive = y > 0.0
    loss = fill & ~positive
    actual = data["signal"][mask]
    return {
        "n": len(p),
        "filled": average(fill),
        "predicted_fill": average(p[:, 0]),
        "positive": average(positive),
        "predicted_positive": average(p[:, 4]),
        "positive_if_filled": average(positive[fill]),
        "predicted_if_filled": average(p[fill, 1]),
        "brier_fill": average((p[:, 0] - fill) ** 2),
        "brier_positive": average((p[:, 4] - positive) ** 2),
        "net": average(y),
        "predicted_net": average(p[:, 5]),
        "mae": average(abs(p[:, 5] - y)),
        "gain": average(y[positive]),
        "predicted_on_wins": average(p[positive, 2]),
        "loss": average(-y[loss]),
        "predicted_on_losses": average(p[loss, 3]),
        "expected_reserved": float(
            (data["reserve"][mask][actual] * p[actual, 5]).sum()
        ),
        "settled_pnl": float(data["settled"][mask][actual].sum()),
    }


def observations(root, first, stop, marks):
    old = first == ACTIVE.start
    series = "transfer" if old else "standard"
    panel = source(root, series)
    meta = json.loads((root / "payoff14" / "fit" / (series + ".json")).read_bytes())
    if meta["training"] != digest(panel):
        raise ValueError("sample changed after forecasting")
    pins = json.loads(panel.read_bytes())
    h = root / "horizon12" / "panel"
    hpins = {} if old else json.loads((h / panel.name).read_bytes())
    ref = root / "capacity13" / "fit"
    references = (
        {} if old else json.loads((ref / "manifest.json").read_bytes())["sha256"]
    )
    for w in range(first, stop):
        if old:
            rows = fetch(marks, pins, w, "panel")
            d = fetch(marks, pins, w, "support")
            cov = fetch(marks, pins, w, "context")["coverage"]
        else:
            rows = get(h, w, hpins)
            d = checked(panel.parent, w, pins)
            cov = load_week(marks, w)["coverage"]
        x = join(rows, d)
        pred = predictions(root, w, x, meta["sha256"])
        standard = (
            pred["spot"] if old else read_prediction(ref / weekfile(w), x, references)
        )
        yield w, x, d, pred["payoff"], standard, cov[np.array(TICKS) // STEP]


def actual_orders(x, book, w, *, clock=TICKS):
    signal, bought = signal_flags(book, w, x, x["names"])
    cash = np.zeros(len(signal))
    pnl = np.zeros(len(signal))
    index = {
        (stamp(w, int(t)), x["names"][j]): i
        for i, (t, j) in enumerate(zip(x["tick"], x["asset"], strict=True))
        if signal[i]
    }
    for r in book.orders:
        key = r["signal"], r["asset"]
        if key in index:
            cash[index[key]] = r["budget"]
    for r in book.trades:
        key = r["signal"], r["asset"]
        if key in index:
            pnl[index[key]] = r["pnl"]
    state = book.weeks[-1]
    if (
        np.any(signal != (cash > 0))
        or state["positions"]
        or state["signals"] > 2 * len(clock)
        or not np.isin(x["tick"][signal], clock).all()
        or int(signal.sum()) != state["signals"]
        or int(bought.sum()) != state["purchases"]
        or abs(pnl.sum() - state["realized"]) > 1e-7
    ):
        raise ValueError("unresolved holdings or mismatched intentions")
    return signal, bought, cash, pnl


def export(f, w, x, d, p, base, scores, flags, ref):
    dates = {t: stamp(w, t) for t in TICKS}
    _, number, value, ok = scores
    signal, bought, reserved, pnl = flags
    for j, t in enumerate(x["tick"]):
        f.writerow(
            [
                dates[int(t)],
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
                base[j, 1],
                base[j, 2],
                int(ref[0][j]),
                int(ref[1][j]),
                ref[2][j],
                ref[3][j],
            ]
        )


def study(root: Path, first, stop):
    if (first, stop) not in (*SPANS, (ACTIVE.start, ACTIVE.stop)):
        raise ValueError("outside frozen study")
    earlier = first == ACTIVE.start
    out = root / "payoff14" / f"result_{first}"
    out.mkdir(parents=True, exist_ok=True)
    marks = root / "holdout13" / "study" if earlier else location(root, first)
    books = {k: Account(first, stop) for k in ("payoff", "capacity")}
    sets = []
    coverage = []
    names = set()
    active = set()
    track = set()
    quality = []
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
                "v13_p_positive",
                "v13_expected_net",
                "v13_signal",
                "v13_bought",
                "v13_reserved",
                "v13_pnl",
            ]
        )
        for w, x, d, p, base, cov in observations(root, first, stop, marks):
            prices = verified_marks(marks, w)
            old = rank(x, base[:, 2], False)
            scores = rank(x, p[:, 5], False)
            merged = {**x, **d}
            books["payoff"].advance(w, merged, prices, scores[0])
            books["capacity"].advance(w, merged, prices, old[0])
            facts = actual_orders(x, books["payoff"], w)
            previous = actual_orders(x, books["capacity"], w)
            export(f, w, x, d, p, base, scores, facts, previous)
            a = arrays(d, p, facts[0], facts[2], facts[3])
            masks = {
                "all": np.ones(len(p), bool),
                "top2": scores[1] <= 2,
                "approved": scores[3],
                "signal": facts[0],
                "bought": facts[1],
            }
            for k, use in masks.items():
                quality.append({"week": monday(w), "set": k, **diagnosis(a, use)})
            sets.append(
                {
                    **a,
                    **masks,
                    "old": base,
                    "old_cash": previous[2],
                    "old_pnl": previous[3],
                }
            )
            coverage.extend((cov >= 2).sum(1).tolist())
            names.update(x["names"][x["asset"]].tolist())
            active.update(x["names"][(cov >= 2).any(0)].tolist())
            track.update(x["names"][(cov > 0).any(0)].tolist())
    totals = {k: b.totals() for k, b in books.items()}
    checks = {
        k: check(b, ((w, verified_marks(marks, w)) for w in range(first, stop)))
        for k, b in books.items()
    }
    if not earlier:
        path = root / "capacity13" / f"result_{first}"
        baseline = read_npz(path / "equity.npz")["capacity"]
        np.testing.assert_array_equal(baseline, books["capacity"].curve)
        if (
            json.loads((path / "summary.json").read_bytes())["accounts"]["capacity"]
            != totals["capacity"]
        ):
            raise ValueError("different V13 baseline")
    combined = {k: np.concatenate([part[k] for part in sets]) for k in sets[0]}
    metrics = {
        k: diagnosis(combined, combined[k])
        for k in ("all", "top2", "approved", "signal", "bought")
    }
    b = combined["old"]
    control = {
        "brier_positive": average((b[:, 1] - (combined["net"] > 0)) ** 2),
        "mae": average(abs(b[:, 2] - combined["net"])),
        "expected_reserved": float(np.sum(combined["old_cash"] * b[:, 2])),
        "settled_pnl": float(np.sum(combined["old_pnl"])),
    }
    report = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": monday(stop),
        "primary": "payoff",
        "accounts": totals,
        "checks": checks,
        "quality": metrics,
        "control": control,
        "coverage": {
            "ticks": len(coverage),
            "forecasts": len(b),
            "scored": len(b),
            "eligible_symbols": len(names),
            "present": len(track),
            "liquid_symbols": len(active),
            "liquid": sum(coverage),
            "minimum_liquid": min(coverage),
            "median_liquid": float(np.median(coverage)),
            "maximum_liquid": max(coverage),
        },
    }
    if stop - first >= 10:
        report["paired"] = paired(
            *[[t["return"] for t in book.weeks] for book in books.values()]
        )
    safe_npz(out / "equity.npz", **{k: b.curve for k, b in books.items()})
    for field in ("orders", "trades", "weeks", "fills"):
        table(
            out / (field + ".csv"),
            [{"policy": k, **r} for k, b in books.items() for r in getattr(b, field)],
        )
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

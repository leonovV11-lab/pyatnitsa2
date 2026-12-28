"""Replay fixed V12 policies on one shared, marked account per case.

python research_launch_horizon_study.py ROOT --first 0 --stop 52
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_launch_book import Account
from research_launch_cash_fit import location
from research_launch_cash_study import fields
from research_launch_horizon import PATH, TICKS, assemble
from research_launch_horizon_model import digest, get, window
from research_launch_metrics import paired
from research_launch_model import groups, identity
from research_launch_panel import (
    STEP,
    load_week,
    mark_data,
    monday,
    read_npz,
    safe_npz,
    stamp,
    weekfile,
)
from research_launch_paths import REASONS
from research_launch_study import compressed, signal_flags, table
from research_launch_tail import write
from research_launch_world import verify

CASES = ("week", "daily", "trail", "world", "ungated", "stress", "momentum")


def rank(x, p, allow_loss, momentum=False):
    """Use executable size at initial account value solely for ordering."""
    if (
        p.shape != x["tick"].shape
        or not np.isfinite(p).all()
        or not np.isfinite(x["turnover"]).all()
    ):
        raise ValueError("invalid scores")
    symbols = x["names"][x["asset"]]
    value = p.copy() if momentum else p * np.minimum(100.0, x["turnover"] * 0.001)
    approved = np.ones(len(p), bool) if allow_loss else p > 0
    numbers = np.empty(len(p), int)
    plan = {}
    for part in groups(x["tick"]):
        seq = part.start + np.lexsort((symbols[part], -value[part]))
        numbers[seq] = np.arange(1, len(seq) + 1)
        order = seq[approved[seq]].tolist()
        check = sorted(
            [i for i in range(part.start, part.stop) if allow_loss or p[i] > 0],
            key=lambda i: (-float(value[i]), str(symbols[i])),
        )
        if check != order:
            raise ValueError("ranking does not agree with scalar comparison")
        if order:
            plan[int(x["tick"][part.start])] = order
    return plan, numbers, value, approved


def exits(rows, name):
    if name not in CASES:
        raise ValueError("unexpected policy")
    if name in ("daily", "trail"):
        return {**rows, **{k: rows[name + "_" + k] for k in PATH}}
    return rows


def pack(w, rows, plan):
    ids = []
    schedule = {}
    for t, seq in plan.items():
        schedule[t] = list(range(len(ids), len(ids) + len(seq)))
        ids.extend(seq)
    return w, {**{k: rows[k][ids] for k in fields()}, "names": rows["names"]}, schedule


def score(early, net, pred, flag):
    if not np.any(flag):
        return {"n": 0}
    early, net, p = early[flag], net[flag], pred[flag]
    win = net > 0
    return {
        "n": len(net),
        "early": float(early.mean()),
        "predicted_early": float(p[:, 0].mean()),
        "brier_early": float(np.mean((p[:, 0] - early) ** 2)),
        "positive": float(win.mean()),
        "predicted_positive": float(p[:, 1].mean()),
        "brier_positive": float(np.mean((p[:, 1] - win) ** 2)),
        "net": float(net.mean()),
        "predicted_net": float(p[:, 2].mean()),
        "mae": float(np.mean(abs(p[:, 2] - net))),
    }


def dataset(root, first, stop):
    h = root / "horizon12"
    if first == 103:
        from research_launch_finish import matrix

        ids, bars = matrix(root)
        data = assemble(load_week(location(root, 103), 103), bars, ids)
        file = h / "frozen.npz"
        receipt = json.loads((h / "frozen.json").read_bytes())
        if (
            receipt["forecast_sha256"] != digest(file)
            or receipt["inputs"] != identity(data)
            or receipt["train"] != list(window(103))
        ):
            raise ValueError("changed final-week predictions")
        frozen = read_npz(file)
        for key, value in frozen.items():
            if key not in ("spot", "market", "train"):
                np.testing.assert_array_equal(data[key], value)
        yield 103, data, frozen
        return
    panel = h / "panel"
    trained = h / "fit"
    config = json.loads((trained / "manifest.json").read_bytes())
    file = panel / "manifest_-16_103.json"
    if digest(file) != config["panels"]:
        raise ValueError("manifest changed")
    pins = json.loads(file.read_bytes())
    for w in range(first, stop):
        rows = get(panel, w, pins)
        path = trained / weekfile(w)
        if digest(path) != config["sha256"][path.name]:
            raise ValueError("forecast changed")
        p = read_npz(path)
        if (
            int(p["week"]) != w
            or str(p["keys"].item()) != identity(rows)
            or p["train"].tolist() != list(window(w))
        ):
            raise ValueError("misaligned forecasts")
        yield w, rows, p


def export(f, w, x, p, ranking, flags):
    _, r, dollars, ok = ranking
    times = {t: stamp(w, t) for t in TICKS}
    for i, t in enumerate(x["tick"]):
        f.writerow(
            [
                times[int(t)],
                x["names"][x["asset"][i]],
                x["reference"][i],
                x["turnover"][i],
                *p["spot"][i],
                dollars[i],
                r[i],
                int(ok[i]),
                int(flags["signal"][i]),
                int(flags["bought"][i]),
                1,
                int(x["early"][i]),
                x["lead"][i],
                *(x[k][i] for k in PATH[:-1]),
                REASONS[x["why"][i]],
                x["daily_net"][i],
                x["trail_net"][i],
                x["stress_net"][i],
                p["world"][i, 2] if "world" in p else "",
                x["momentum"][i, 0],
            ]
        )


def study(root: Path, first, stop):
    if (first, stop) not in ((0, 52), (52, 100), (100, 103), (103, 104)):
        raise ValueError("unregistered interval")
    tail = first == 103
    out = root / "horizon12" / f"result_{first}"
    out.mkdir(exist_ok=True)
    base = location(root, first)
    marks = root / "finish12" / "study" if tail else base
    policies = ("week",) if tail else CASES
    books = {
        k: Account("stress" if k == "stress" else "full", first, stop) for k in policies
    }
    stored: dict[str, list] = {k: [] for k in policies}
    values = []
    quality = []
    sizes = []
    liquid = set()
    observed = set()
    names = set()
    with compressed(out / "forecasts.csv.gz") as f:
        f.writerow(
            [
                "time_msk",
                "asset",
                "price",
                "hourly_usdt",
                "p_early",
                "p_positive",
                "expected_net",
                "relative",
                "expected_usdt",
                "rank",
                "approved",
                "signal",
                "bought",
                "scored",
                "early",
                "lead",
                *PATH,
                "daily_net",
                "trail_net",
                "stress_net",
                "world_expected_net",
                "prior_return",
            ]
        )
        for w, x, p in dataset(root, first, stop):
            mark = mark_data(marks, w)
            coverage = load_week(base, w)["coverage"][np.asarray(TICKS) // STEP]
            sizes.extend((coverage >= 2).sum(1).tolist())
            observed.update(x["names"][(coverage > 0).any(0)].tolist())
            liquid.update(x["names"][(coverage >= 2).any(0)].tolist())
            names.update(x["names"][x["asset"]].tolist())
            pred = p["spot"]
            primary = rank(x, pred[:, 2], False)
            for k, b in books.items():
                if k == "momentum":
                    plan = rank(x, x["momentum"][:, 0], True, momentum=True)[0]
                elif k == "world":
                    plan = rank(x, p["world"][:, 2], False)[0]
                elif k == "ungated":
                    plan = rank(x, pred[:, 2], True)[0]
                else:
                    plan = primary[0]
                adjusted = exits(x, k)
                state = b.advance(w, adjusted, mark, plan)
                if state["positions"] or state["signals"] > 10:
                    raise ValueError("unresolved holdings or too many proposals")
                stored[k].append(pack(w, adjusted, plan))
            signal, bought = signal_flags(books["week"], w, x, x["names"])
            current = books["week"].weeks[-1]
            if (
                signal.sum() != current["signals"]
                or bought.sum() != current["purchases"]
            ):
                raise ValueError("unmatched decisions")
            flags = {
                "all": np.ones(len(pred), bool),
                "top2": primary[1] <= 2,
                "approved": primary[3],
                "signal": signal,
                "bought": bought,
            }
            export(f, w, x, p, primary, flags)
            data = (x["early"], x["net"], pred)
            values.append({**flags, "early": data[0], "net": data[1], "pred": pred})
            for key, flag in flags.items():
                quality.append({"week": monday(w), "set": key, **score(*data, flag)})
            print("ledger", w, flush=True)
    all_data = {k: np.concatenate([d[k] for d in values]) for k in values[0]}
    results = {
        k: score(all_data["early"], all_data["net"], all_data["pred"], all_data[k])
        for k in ("all", "top2", "approved", "signal", "bought")
    }
    totals = {k: b.totals() for k, b in books.items()}
    checks = {
        k: verify(marks, stored[k], b, totals[k], first, stop) for k, b in books.items()
    }
    n = results["all"]["n"]
    report = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": monday(stop),
        "primary": "week",
        "accounts": totals,
        "quality": results,
        "checks": checks,
        "coverage": {
            "ticks": len(sizes),
            "present": len(observed),
            "liquid_symbols": len(liquid),
            "eligible_symbols": len(names),
            "minimum_liquid": min(sizes),
            "maximum_liquid": max(sizes),
            "median_liquid": float(np.median(sizes)),
            "liquid": sum(sizes),
            "forecasts": n,
            "scored": n,
        },
    }
    if stop - first >= 10:
        report["paired"] = {
            k: paired(
                [r["return"] for r in books["week"].weeks],
                [r["return"] for r in b.weeks],
            )
            for k, b in books.items()
            if k != "week"
        }
    safe_npz(out / "equity.npz", **{k: b.curve for k, b in books.items()})
    for field in ("orders", "trades", "weeks"):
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

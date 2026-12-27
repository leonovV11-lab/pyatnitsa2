"""Portfolio replay and per-forecast exports for a fixed interval.

python research_launch_study.py PANEL MODELS RESULTS --first 0 --stop 52
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from research_launch_book import POLICIES, Account, plan
from research_launch_metrics import Score, by_probability, paired, separate
from research_launch_model import ARMS, inputs, load_predictions, validation
from research_launch_panel import (
    WEEK,
    load_week,
    mark_data,
    monday,
    safe_npz,
    stamp,
)
from research_launch_paths import REASONS, WINDOW


@contextmanager
def compressed(path: Path):
    with (
        path.open("wb") as dest,
        gzip.GzipFile(
            filename="", mode="wb", compresslevel=5, fileobj=dest, mtime=0
        ) as gz,
        io.TextIOWrapper(gz, encoding="utf8", newline="") as file,
    ):
        yield csv.writer(file, lineterminator="\n")


def table(path: Path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def schedules(panel, forecasts, w):
    known = {k: panel[k] for k in ("tick", "asset", "features", "eligible", "late")}
    return {
        a: plan(known, forecasts[a if a in ARMS else "full"], a, w) for a in POLICIES
    }


def signal_flags(account, w, obs, names):
    decided = {
        (o["tick"] - w * WEEK, o["asset"]): o["status"]
        for o in account.orders
        if w * WEEK <= o["tick"] < (w + 1) * WEEK
    }
    status = np.array(
        [
            decided.get((t, names[i]), "")
            for t, i in zip(obs["tick"], obs["asset"], strict=True)
        ]
    )
    return status != "", status == "bought"


FORECAST = (
    "p_early",
    "p_positive",
    "p_up",
    "q10",
    "q50",
    "q90",
    "estimate",
    "shift",
    "adjusted",
    "rank",
    "approved",
)
LABEL = (
    "early",
    "lead",
    "hit",
    "too_soon",
    "change24",
    "entry",
    "exit",
    "in_price",
    "out_price",
    "net",
    "why",
    "stress_net",
)
HEADER = (
    "time_msk",
    "asset",
    "price",
    "hourly_usdt",
    "r1h",
    "r4h",
    *FORECAST,
    "signal",
    "bought",
    "scored",
    *LABEL,
    "base_p_early",
    "flow_p_early",
    "swap_p_early",
)


def export_forecasts(file, w, obs, all_f, names, signal, bought, scored):
    full = all_f["full"]
    date = {t: stamp(w, t) for t in np.unique(obs["tick"])}

    def pretty(value):
        if isinstance(value, (int, np.integer, np.bool_)):
            return int(value)
        return f"{value:.12g}" if np.isfinite(value) else ""

    for i, t in enumerate(obs["tick"]):
        labels = (
            [
                pretty(obs[k][i]) if k != "why" else REASONS[int(obs[k][i])]
                for k in LABEL
            ]
            if scored[i]
            else [""] * len(LABEL)
        )
        file.writerow(
            [
                date[t],
                names[obs["asset"][i]],
                pretty(obs["reference"][i]),
                pretty(obs["turnover"][i]),
                pretty(obs["features"][i, 1]),
                pretty(obs["features"][i, 2]),
                *(pretty(full[k][i]) for k in FORECAST),
                int(signal[i]),
                int(bought[i]),
                int(scored[i]),
                *labels,
                *(pretty(all_f[arm]["p_early"][i]) for arm in ARMS[1:]),
            ]
        )


def frequencies(panel):
    ok = panel["eligible"]
    return (
        int(ok.sum()),
        int(panel["early"][ok].sum()),
        int((panel["net"][ok] > 0).sum()),
    )


def study(root: Path, dest: Path, out: Path, first: int, stop: int):
    if not 0 <= first < stop <= 100:
        raise ValueError("invalid evaluation interval")
    out.mkdir(exist_ok=True, parents=True)
    accounts = {a: Account(a, first, stop) for a in POLICIES}
    stats = {a: defaultdict(Score) for a in ARMS}
    last = {a: {} for a in ARMS}
    baseline = {}
    weekly_quality = []
    index = set()
    liquid = set()
    candidates = set()
    seen = set()
    coverage = Counter()
    counts = []
    with compressed(out / "forecasts.csv.gz") as file:
        file.writerow(HEADER)
        for w in range(first, stop):
            panel = load_week(root, w)
            prices = mark_data(root, w)
            names = panel["names"].tolist()
            ticks = panel["tick"]
            obs = inputs(panel)
            forecasts = {arm: load_predictions(dest, w, obs, arm) for arm in ARMS}
            lists = schedules(panel, forecasts, w)
            for a, account in accounts.items():
                account.advance(w, panel, prices, lists[a])
            for k in (*LABEL, "reference"):
                obs[k] = panel[k][panel["eligible"]]
            coverage["ticks"] += len(panel["coverage"])
            if not index:
                index.update(names)
            elif index != set(names):
                raise ValueError("changed symbol universe")
            seen.update(np.array(names)[(panel["coverage"] > 0).any(axis=0)].tolist())
            liquid.update(
                np.array(names)[(panel["coverage"] >= 2).any(axis=0)].tolist()
            )
            candidates.update(
                np.array(names)[(panel["coverage"] == 3).any(axis=0)].tolist()
            )
            counts.extend((panel["coverage"] >= 2).sum(axis=1).tolist())
            coverage["liquid"] += len(ticks)
            coverage["forecasts"] += len(obs["tick"])
            coverage["late"] += int(panel["late"].sum())
            valid = obs["tick"].astype(np.int64) + WINDOW < (stop - w) * WEEK
            coverage["scored"] += int(valid.sum())
            baseline[w] = frequencies(panel)
            for u in validation(w):
                if u not in baseline:
                    baseline[u] = frequencies(load_week(root, u))
            total, early, positive = np.sum(
                [baseline[u] for u in validation(w)], axis=0
            )
            if total <= 0:
                raise ValueError("empty training prior")
            prior = (float(early / total), float(positive / total))
            for arm, preds in forecasts.items():
                mask = valid & preds["approved"]
                signal, bought = signal_flags(accounts[arm], w, obs, names)
                if int(signal.sum()) != accounts[arm].weeks[-1]["signals"] or np.any(
                    signal & ~mask
                ):
                    raise ArithmeticError("warning and budget decisions differ")
                if arm == "full":
                    export_forecasts(
                        file, w, obs, forecasts, names, signal, bought, valid
                    )
                    coverage["top"] += int((valid & preds["top"]).sum())
                    coverage["top_and_early"] += int(
                        (valid & preds["top"] & preds["above"]).sum()
                    )
                    coverage["top_early_gross_score"] += int(
                        (
                            valid
                            & preds["top"]
                            & preds["above"]
                            & (preds["estimate"] > 0)
                        ).sum()
                    )
                    coverage["approved"] += int(mask.sum())
                masks = {
                    "all": valid,
                    "first_two": valid & (preds["rank"] <= 2),
                    "first_early": valid & by_probability(obs, preds),
                    "approved": mask,
                    "distinct": separate(obs, mask, w, last[arm]),
                    "signals": signal,
                    "bought": bought,
                }
                for tag, keep in masks.items():
                    stats[arm][tag].add(obs, preds, keep, prior)
                    if tag in ("all", "first_two", "first_early"):
                        current = Score()
                        current.add(obs, preds, keep, prior)
                        detail = current.report()
                        weekly_quality.append(
                            {
                                "week": monday(w),
                                "arm": arm,
                                "set": tag,
                                **{
                                    k: v
                                    for k, v in detail.items()
                                    if not k.startswith("bins_")
                                },
                            }
                        )
            print(monday(w), "scored", int(valid.sum()), flush=True)
    models = {a: {k: s.report() for k, s in data.items()} for a, data in stats.items()}
    comparisons = {}
    for key in ("brier_early", "brier_positive", "mean_net", "early_rate"):
        for tag in ("all", "first_two", "first_early"):

            def series(a, key=key, tag=tag):
                return [
                    r[key] for r in weekly_quality if r["arm"] == a and r["set"] == tag
                ]

            for other in ARMS[1:]:
                x = series("full")
                y = series(other)
                if all(z is not None for z in x + y):
                    comparisons[f"{tag}.{key}.full_minus_{other}"] = paired(x, y)
    actual = {a: b.totals() for a, b in accounts.items()}
    coverage.update(
        {
            "indexed": len(index),
            "present": len(seen),
            "liquid_symbols": len(liquid),
            "eligible_symbols": len(candidates),
            "median_liquid": float(np.median(counts)),
            "maximum_liquid": max(counts),
            "multiple": sum(n >= 2 for n in counts),
        }
    )
    result = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": monday(stop),
        "accounts": actual,
        "models": models,
        "paired": comparisons,
        "coverage": dict(coverage),
    }
    # Keep the complete 5-minute series for checking weekly valuation, not just closed PnL.
    safe_npz(out / "equity.npz", **{a: b.curve for a, b in accounts.items()})
    for field in ("weeks", "trades", "orders"):
        table(
            out / (field + ".csv"),
            [
                {"policy": a, **r}
                for a, b in accounts.items()
                for r in getattr(b, field)
            ],
        )
    table(out / "weekly_quality.csv", weekly_quality)
    (out / "summary.json").write_text(
        json.dumps(
            result, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf8",
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "models", "out"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--first", type=int, required=True)
    cli.add_argument("--stop", type=int, required=True)
    args = cli.parse_args()
    study(args.root, args.models, args.out, args.first, args.stop)

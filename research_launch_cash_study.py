"""Chronological V10 cash study. Every portfolio has the same initial budget.

python research_launch_cash_study.py ROOT --first 52 --stop 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_launch_book import Account
from research_launch_cash_fit import (
    FIELDS,
    location,
    predictions,
    raw_forecasts,
    transforms,
)
from research_launch_cash_model import POLICIES, rank_cash
from research_launch_metrics import paired
from research_launch_model import (
    assessment,
    combine,
    distribution,
    groups,
    identity,
    inputs,
    labeled,
)
from research_launch_panel import (
    WEEK,
    load_week,
    mark_data,
    monday,
    read_npz,
    safe_npz,
    stamp,
    weekfile,
)
from research_launch_paths import REASONS, STOP, WINDOW
from research_launch_study import LABEL, compressed, signal_flags, table
from research_launch_tail import write
from research_launch_world import verify

SPANS = ((0, 52), (52, 100), (100, 103), (103, 104))
BANDS = ("q10", "q50", "q90", "p_up")
MAIN = ("all", "first_two", "first_early", "approved", "signals", "bought")


def arm_for(name):
    if name not in POLICIES:
        raise ValueError("invalid arm")
    return "full" if name in ("percent", "ungated", "stress") else name


def fields():
    return (
        "asset",
        "tick",
        "reference",
        "turnover",
        *(
            p + k
            for k in ("entry", "exit", "in_price", "out_price", "why")
            for p in ("", "stress_")
        ),
    )


def tickets(rows, net, policy, w, ranking=None):
    """Check the matrix ranking separately with a scalar, symbol-based comparator."""
    obs = inputs(rows)
    scores = rank_cash(obs, net, policy) if ranking is None else ranking
    ids = np.flatnonzero(rows["eligible"])
    schedule = {}
    positions = defaultdict(list)
    keep = []
    symbols = rows["names"]
    for parts in groups(obs["tick"]):
        t = int(obs["tick"][parts.start])

        def key(i):
            amount = (
                1.0
                if policy == "percent"
                else min(float(obs["turnover"][i]) / 1000, 100.0)
            )
            return -float(net[i]) * amount, str(symbols[int(obs["asset"][i])])

        scalar = sorted(
            (
                j
                for j in range(parts.start, parts.stop)
                if policy == "ungated" or net[j] > 0
            ),
            key=key,
        )
        order = parts.start + np.argsort(scores["rank"][parts])
        ordered = order[scores["approved"][order]].tolist()
        if scalar != ordered:
            raise ValueError("incorrect ticket ranking")
        if not ordered:
            continue
        actual = ids[ordered].tolist()
        schedule[t] = actual
        positions[t] = list(range(len(keep), len(keep) + len(actual)))
        keep.extend(actual)
    sparse = {k: rows[k][keep] for k in fields()}
    sparse["names"] = symbols
    return schedule, (w, sparse, dict(positions))


def mature(ticks, w, stop, days):
    limit = (stop - w - 1) * WEEK + days * 288
    if np.any(ticks < 0) or np.any(ticks >= min(limit, WEEK)):
        raise ValueError("forecast outside study")
    return ticks.astype(np.int64) + WINDOW < limit


def mean(v):
    return float(np.mean(v)) if len(v) else None


def quality(obs, pred, mask):
    n = int(mask.sum())
    filled = obs["entry"] > 0
    won = obs["net"] > 0
    known = mask & filled & np.isfinite(pred["positive_if_filled"])
    lead = obs["lead"][mask & obs["early"]]
    out = {
        "n": n,
        "mean_net": mean(obs["net"][mask]),
        "mean_forecast": mean(pred["net"][mask]),
        "filled": int(filled[mask].sum()),
        "positive": int(won[mask].sum()),
        "win_if_filled": mean(won[mask & filled]),
        "conditional_n": int(known.sum()),
        "forecast_win_if_filled": mean(pred["positive_if_filled"][known]),
        "conditional_brier": mean(
            (pred["positive_if_filled"][known] - won[known]) ** 2
        ),
        "median_lead": float(np.median(lead)) if len(lead) else None,
    }
    for name, actual in (
        ("filled", filled),
        ("positive", won),
        ("early", obs["early"]),
        ("stop", obs["why"] == STOP),
    ):
        p = pred[name][mask]
        y = actual[mask]
        out[name + "_rate"] = mean(y)
        out["forecast_" + name] = mean(p)
        out["brier_" + name] = mean((p - y) ** 2)
    return out


def bands(root, w, obs, cache):
    """Keep V8's frozen price interval separate from the new net model."""
    name = "all" if w < 103 else "tape"
    if w == 103:
        d = read_npz(root / "cash10" / "fit" / "tape_transfer.npz")
        if d["keys"].item() != identity(obs) or not np.array_equal(
            d["train"], np.arange(76, 102)
        ):
            raise ValueError("wrong transfer")
        raw = d["tape"]
    else:
        raw = raw_forecasts(root, w, obs)[name]
    for k in list(cache):
        if k < w - 5:
            del cache[k]
    for k in range(w - 5, w - 1):
        if k not in cache:
            x = labeled(load_week(location(root, k), k))
            score = raw_forecasts(root, k, x)[name]
            cache[k] = assessment(x, combine(x, score))
    q, _ = distribution(obs, combine(obs, raw), [cache[k] for k in range(w - 5, w - 1)])
    return dict(zip(BANDS, q.T, strict=True))


def number(x):
    if isinstance(x, (np.integer, np.bool_)):
        return int(x)
    return format(x, ".12g") if np.isfinite(x) else ""


def export(f, w, obs, names, all_p, case, scores, valid, signal, filled, interval):
    dates = {k: stamp(w, k) for k in np.unique(obs["tick"])}
    p = all_p[case]
    for i, t in enumerate(obs["tick"]):
        labels = (
            [
                number(obs[k][i]) if k != "why" else REASONS[int(obs[k][i])]
                for k in LABEL
            ]
            if valid[i]
            else [""] * len(LABEL)
        )
        f.writerow(
            [
                dates[t],
                names[obs["asset"][i]],
                number(obs["reference"][i]),
                number(obs["turnover"][i]),
                *(number(p[k][i]) for k in FIELDS),
                *(number(interval[k][i]) for k in BANDS),
                number(scores["cash"][i]),
                scores["rank"][i],
                int(scores["approved"][i]),
                int(signal[i]),
                int(filled[i]),
                int(valid[i]),
                *labels,
                *(number(all_p[n]["net"][i]) for n in transforms(w) if n != case),
            ]
        )


def masks(obs, pred, score, valid, signal, filled):
    if (
        np.any(signal & ~score["approved"])
        or np.any(filled & ~signal)
        or np.any(signal & ~valid)
    ):
        raise ValueError("unauthorized notification")
    early = np.zeros(len(valid), bool)
    for group in groups(obs["tick"]):
        order = np.lexsort((obs["asset"][group], -pred["early"][group]))
        early[group.start + order[:2]] = True
    return {
        "all": valid,
        "first_two": valid & (score["rank"] <= 2),
        "first_early": valid & early,
        "approved": valid & score["approved"],
        "signals": signal,
        "bought": filled,
    }


def concat(chunks):
    return {k: np.concatenate([row[k] for row in chunks]) for k in chunks[0]}


def study(root: Path, first: int, stop: int):
    if (first, stop) not in SPANS:
        raise ValueError("only the prespecified intervals")
    brief = first == 103
    days = 6 if brief else 7
    case = "portable" if brief else "full"
    members = transforms(first) if brief else POLICIES
    folder = root / "cash10" / "fit"
    pins = json.loads(
        (
            folder / ("manifest_103_104.json" if brief else "manifest_0_103.json")
        ).read_bytes()
    )["sha256"]
    out = root / "cash10" / ("result_" + str(first))
    out.mkdir(exist_ok=True)
    books = {
        k: Account("stress" if k == "stress" else "full", first, stop, days=days)
        for k in members
    }
    stored: dict[str, list] = {k: [] for k in books}
    cache = {}
    quality_rows = []
    labels = []
    forecasts = []
    subsets = []
    sizes = []
    assets = set()
    active = set()
    observed = set()
    counter = 0
    price_n = hits = 0
    source = location(root, first)
    with compressed(out / "forecasts.csv.gz") as f:
        f.writerow(
            [
                "time_msk",
                "asset",
                "price",
                "hourly_usdt",
                *("forecast_" + k for k in FIELDS),
                *BANDS,
                "expected_usdt",
                "rank",
                "approved",
                "signal",
                "bought",
                "scored",
                *LABEL,
                *(k + "_net" for k in transforms(first) if k != case),
            ]
        )
        for w in range(first, stop):
            rows = load_week(source, w)
            marks = mark_data(source, w)
            obs = inputs(rows)
            name = weekfile(w)
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != pins[name]:
                raise ValueError("prediction data changed")
            all_p = predictions(folder, w, obs)
            intervals = bands(root, w, obs, cache)
            pred = all_p[case]
            score = rank_cash(obs, pred["net"], case)
            for k, acc in books.items():
                values = all_p[arm_for(k)]["net"]
                plan, sparse = tickets(rows, values, k, w, score if k == case else None)
                acc.advance(w, rows, marks, plan)
                stored[k].append(sparse)
            valid = mature(obs["tick"], w, stop, days)
            signal, bought = signal_flags(books[case], w, obs, rows["names"])
            if int(signal.sum()) != books[case].weeks[-1]["signals"]:
                raise ValueError("unmatched signals")
            for field in (*LABEL, "reference"):
                obs[field] = rows[field][rows["eligible"]]
            data = {k: obs[k] for k in ("entry", "why", "net", "early", "lead")}
            labels.append(data)
            forecasts.append(pred)
            flags = masks(obs, pred, score, valid, signal, bought)
            subsets.append(flags)
            for key, flag in flags.items():
                quality_rows.append(
                    {"week": monday(w), "set": key, **quality(data, pred, flag)}
                )
            export(
                f,
                w,
                obs,
                rows["names"],
                all_p,
                case,
                score,
                valid,
                signal,
                bought,
                intervals,
            )
            market = rows["coverage"][: days * 6]
            sizes.extend((market >= 2).sum(1).tolist())
            observed.update(rows["names"][(market > 0).any(0)].tolist())
            active.update(rows["names"][(market >= 2).any(0)].tolist())
            assets.update(rows["names"][obs["asset"]].tolist())
            counter += len(valid)
            change = obs["change24"]
            use = valid & np.isfinite(change)
            hits += int(
                (
                    use & (intervals["q10"] <= change) & (intervals["q90"] >= change)
                ).sum()
            )
            price_n += int(use.sum())
            print("scored", w, flush=True)
    all_obs = concat(labels)
    all_p = concat(forecasts)
    sums = {k: quality(all_obs, all_p, flag) for k, flag in concat(subsets).items()}
    totals = {k: b.totals() for k, b in books.items()}
    checks = {}
    for k, b in books.items():
        checks[k] = verify(source, stored[k], b, totals[k], first, stop)
        print("verified", k, checks[k], flush=True)
        if brief:
            totals[k]["return_after_first_day"] = b.curve[-1] / b.curve[288] - 1.0
    report = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": stamp(stop - 1, days * 288)[:10],
        "days": (stop - first) * days,
        "primary": case,
        "accounts": totals,
        "checks": checks,
        "quality": sums,
        "coverage": {
            "present": len(observed),
            "liquid_symbols": len(active),
            "eligible_symbols": len(assets),
            "ticks": len(sizes),
            "liquid": sum(sizes),
            "minimum_liquid": min(sizes),
            "median_liquid": float(np.median(sizes)),
            "maximum_liquid": max(sizes),
            "forecasts": counter,
            "scored": sums["all"]["n"],
            "mature_price": price_n,
            "inside_v8_band": hits,
        },
    }
    if stop - first >= 10:
        report["paired"] = {
            k: paired(
                [r["return"] for r in books[case].weeks], [r["return"] for r in b.weeks]
            )
            for k, b in books.items()
            if k != case
        }
    safe_npz(out / "equity.npz", **{k: b.curve for k, b in books.items()})
    for field in ("orders", "trades", "weeks"):
        table(
            out / (("partial" if brief and field == "weeks" else field) + ".csv"),
            [{"policy": k, **r} for k, b in books.items() for r in getattr(b, field)],
        )
    table(out / "quality.csv", quality_rows)
    write(out / "summary.json", report)
    return report


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("--first", type=int, required=True)
    args.add_argument("--stop", type=int, required=True)
    p = args.parse_args()
    study(p.root, p.first, p.stop)

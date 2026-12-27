"""Historical V8 replay. No exchange, credentials, notifications or live state."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research_launch_book import Account, plan
from research_launch_check_book import audit
from research_launch_learn import MODELS, SUPPLEMENT, context_hash, forecast, get_raw
from research_launch_metrics import Score, by_probability, paired, separate
from research_launch_model import inputs, labeled, validation
from research_launch_panel import WEEK, load_week, mark_data, monday, safe_npz, stamp
from research_launch_paths import REASONS, WINDOW
from research_launch_study import FORECAST, LABEL, compressed, signal_flags, table
from research_launch_verify import rank

BOOKS = (*MODELS, "stress")
HEAD = (
    "time_msk",
    "asset",
    "price",
    "hourly_usdt",
    "r1h",
    "r4h",
    *FORECAST,
    "market",
    "relative",
    "signal",
    "bought",
    "scored",
    *LABEL,
    "tape_adjusted",
    "tape_p_early",
    "tape_p_positive",
)
GROUPS = (
    "all",
    "first_two",
    "first_early",
    "approved",
    "distinct",
    "signals",
    "bought",
)


def predictions(panel, fit, digest, w, cache, rows=None):
    """Current labels are never passed to forecast, including for a shadow week."""
    for key in list(cache):
        if key not in validation(w):
            del cache[key]
    for u in validation(w):
        if u not in cache:
            ex = labeled(load_week(panel, u))
            cache[u] = (ex, get_raw(fit, u, ex, digest))
    obs = inputs(rows if rows is not None else load_week(panel, w))
    raw = get_raw(fit, w, obs, digest)
    preds = {arm: forecast(obs, raw, w, cache, arm) for arm in MODELS}
    return obs, preds


def exports(f, w, rows, models, names, signal, filled, valid):
    best = models["all"]
    tape = models["tape"]
    dates = {k: stamp(w, k) for k in np.unique(rows["tick"])}

    def pretty(x):
        if isinstance(x, (np.integer, np.bool_, int)):
            return int(x)
        return f"{x:.12g}" if np.isfinite(x) else ""

    for i, t in enumerate(rows["tick"]):
        labels = (
            [
                pretty(rows[k][i]) if k != "why" else REASONS[int(rows[k][i])]
                for k in LABEL
            ]
            if valid[i]
            else [""] * len(LABEL)
        )
        f.writerow(
            [
                dates[t],
                names[rows["asset"][i]],
                pretty(rows["reference"][i]),
                pretty(rows["turnover"][i]),
                pretty(rows["features"][i, 1]),
                pretty(rows["features"][i, 2]),
                *(pretty(best[k][i]) for k in FORECAST),
                pretty(best["absolute"][i] - best["relative"][i]),
                pretty(best["relative"][i]),
                int(signal[i]),
                int(filled[i]),
                int(valid[i]),
                *labels,
                *(pretty(tape[k][i]) for k in ("adjusted", "p_early", "p_positive")),
            ]
        )


def score_week(obs, pred, valid, signal, bought, w, last, prior, stats, arm):
    approved = valid & pred["approved"]
    masks = {
        "all": valid,
        "first_two": valid & (pred["rank"] <= 2),
        "first_early": valid & by_probability(obs, pred),
        "approved": approved,
        "distinct": separate(obs, approved, w, last),
        "signals": signal,
        "bought": bought,
    }
    if np.any(signal & ~approved) or np.any(bought & ~signal):
        raise AssertionError("unsupported notification")
    rows = []
    for label, mask in masks.items():
        stats[label].add(obs, pred, mask, prior)
        bucket = Score()
        bucket.add(obs, pred, mask, prior)
        r = bucket.report()
        rows.append(
            {
                "week": monday(w),
                "arm": arm,
                "set": label,
                **{k: v for k, v in r.items() if not k.startswith("bins_")},
            }
        )
    return rows


def record(rows, pred, w, mode):
    # Independently rank all candidates. Keep the rows needed to reproduce
    # the attempted and skipped fills, with no information about selection
    # derived from the resulting PnL.
    known = {k: rows[k] for k in ("asset", "tick", "features", "eligible")}
    proposed = plan(known, pred, mode, w)
    independent = rank(w, known, pred, mode)
    if proposed != independent:
        raise AssertionError("independent ranking mismatch")
    keep = [i for t in sorted(independent) for i in independent[t]]
    fields = (
        "asset",
        "turnover",
        "reference",
        "tick",
        "entry",
        "exit",
        "why",
        "in_price",
        "out_price",
        "stress_entry",
        "stress_exit",
        "stress_why",
        "stress_in_price",
        "stress_out_price",
    )
    data = {k: rows[k][keep] for k in fields}
    data["names"] = rows["names"]
    plan_copy = defaultdict(list)
    for i, t in enumerate(data["tick"]):
        plan_copy[int(t)].append(i)
    return proposed, (w, data, dict(plan_copy))


def verify(panel, recorded, account, totals, first, stop):
    events = ((w, rows, mark_data(panel, w), orders) for w, rows, orders in recorded)
    check = audit(
        events, first, stop, account.name, phase=account.phase, days=account.days
    )
    np.testing.assert_allclose(check["curve"], account.curve, rtol=0, atol=1e-8)
    for k in (
        "trades",
        "wins",
        "signals",
        "target_weeks",
        "fixed_target_weeks",
        "fees",
        "impact",
        "gross",
        "peak_slots",
        "min_cash",
        "mean_exposure",
        "stale_marks",
    ):
        np.testing.assert_allclose(
            check[k], totals["winning_trades" if k == "wins" else k], atol=1e-8, rtol=0
        )
    for row, week in zip(check["weekly"], account.weeks, strict=True):
        for key, value in row.items():
            np.testing.assert_allclose(
                float(value), float(week[key]), atol=1e-8, rtol=0
            )
    return {
        "marks": len(account.curve),
        "trades": totals["trades"],
        "max_error": float(np.max(np.abs(check["curve"] - account.curve))),
    }


def compare(books, details):
    result = {}

    def values(arm):
        return [r["return"] for r in books[arm].weeks]

    for arm in BOOKS[1:]:
        comp = {"weekly_return": paired(values("all"), values(arm))}
        if arm in MODELS:
            for subset in ("all", "first_two", "first_early"):
                for key in ("brier_early", "brier_positive", "mean_net", "early_rate"):

                    def seq(a, field=key, tag=subset):
                        return [
                            r[field]
                            for r in details
                            if r["arm"] == a and r["set"] == tag
                        ]

                    x, y = seq("all"), seq(arm)
                    if None not in x + y:
                        comp[subset + "." + key] = paired(x, y)
        result["all_minus_" + arm] = comp
    return result


def study(panel: Path, context: Path, fit: Path, out: Path, first: int, stop: int):
    if not 0 <= first < stop <= 103:
        raise ValueError("invalid interval")
    out.mkdir(exist_ok=True, parents=True)
    digest, _ = context_hash(context)
    cache = {}
    books = {
        k: Account("stress" if k == "stress" else "full", first, stop) for k in BOOKS
    }
    stats = {arm: {label: Score() for label in GROUPS} for arm in MODELS}
    recorded = {k: [] for k in BOOKS}
    last = {k: {} for k in MODELS}
    coverage = Counter()
    ticks = []
    seen = set()
    liquid = set()
    candidates = set()
    quality = []
    with compressed(out / "forecasts.csv.gz") as f:
        f.writerow(HEAD)
        for w in range(first, stop):
            rows = load_week(panel, w)
            marks = mark_data(panel, w)
            obs, models = predictions(panel, fit, digest, w, cache, rows)
            for policy, acc in books.items():
                pred = models["all" if policy == "stress" else policy]
                schedule, sparse = record(rows, pred, w, acc.name)
                acc.advance(w, rows, marks, schedule)
                recorded[policy].append(sparse)
            names = rows["names"]
            valid = obs["tick"].astype(np.int64) + WINDOW < (stop - w) * WEEK
            for k in (*LABEL, "reference"):
                obs[k] = rows[k][rows["eligible"]]
            prior_net = np.concatenate([ex["net"] for ex, _ in cache.values()])
            prior_early = np.concatenate([ex["early"] for ex, _ in cache.values()])
            prior = float(prior_early.mean()), float(np.mean(prior_net > 0))
            for arm, pred in models.items():
                signal, bought = signal_flags(books[arm], w, obs, names)
                if signal.sum() != books[arm].weeks[-1]["signals"]:
                    raise AssertionError("mismatched signal count")
                if arm == "all":
                    exports(f, w, obs, models, names, signal, bought, valid)
                quality.extend(
                    score_week(
                        obs,
                        pred,
                        valid,
                        signal,
                        bought,
                        w,
                        last[arm],
                        prior,
                        stats[arm],
                        arm,
                    )
                )
            universe = rows["coverage"]
            seen.update(names[(universe > 0).any(axis=0)].tolist())
            liquid.update(names[(universe >= 2).any(axis=0)].tolist())
            candidates.update(names[(universe == 3).any(axis=0)].tolist())
            ticks.extend(np.sum(universe >= 2, axis=1).tolist())
            coverage.update(
                ticks=len(universe),
                liquid=len(rows["tick"]),
                forecasts=len(valid),
                scored=int(valid.sum()),
                approved=int((valid & models["all"]["approved"]).sum()),
            )
            print("scored", monday(w), len(valid), flush=True)
    scope: dict[str, float] = dict(coverage)
    scope.update(
        median_liquid=float(np.median(ticks)),
        maximum_liquid=max(ticks),
        minimum_liquid=min(ticks),
        multiple=sum(n >= 2 for n in ticks),
        present=len(seen),
        liquid_symbols=len(liquid),
        eligible_symbols=len(candidates),
    )
    totals = {arm: book.totals() for arm, book in books.items()}
    checks = {}
    for key, book in books.items():
        checks[key] = verify(panel, recorded[key], book, totals[key], first, stop)
        print("verified", key, checks[key], flush=True)
    report = {
        "first": first,
        "stop": stop,
        "from_msk": monday(first),
        "until_msk": monday(stop),
        "accounts": totals,
        "checks": checks,
        "coverage": scope,
        "context": digest,
        "supplemental": SUPPLEMENT,
        "paired": compare(books, quality),
        "models": {
            arm: {k: v.report() for k, v in s.items()} for arm, s in stats.items()
        },
    }
    safe_npz(out / "equity.npz", **{k: book.curve for k, book in books.items()})
    for field in ("orders", "trades", "weeks"):
        table(
            out / (field + ".csv"),
            [{"policy": k, **r} for k, b in books.items() for r in getattr(b, field)],
        )
    table(out / "weekly_quality.csv", quality)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "context", "fit", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    a = parser.parse_args()
    study(a.panel, a.context, a.fit, a.out, a.first, a.stop)

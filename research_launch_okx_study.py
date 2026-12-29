"""Offline OKX walk-forward study. No trading, network, or account access.

python research_launch_okx_study.py CACHE RECEIPTS.json RESULTS

The public history must be captured separately. All books use the same
clock. Hindsight allocation is computed only after every book is closed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_launch_carry_rank import WINDOW
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_okx_book import AMOUNT, POLICIES, Account
from research_launch_okx_fills import HORIZON, Grid
from research_launch_okx_model import (
    FACTORS,
    HOUR,
    LENGTH,
    PAST,
    Estimates,
    Memory,
    Observation,
    View,
    features,
)
from research_launch_okx_paths import calendar, load_history, mature, strength, upper
from research_launch_okx_source import START, STOP, WARM
from research_launch_panel import safe_npz

METRICS = (
    "up",
    "low",
    "median",
    "high",
    "expected",
    "p_win",
    "p_fill",
    "score",
    "old",
    "recent",
    "count",
    "times",
    "symbols",
    "distance",
)


@dataclass
class Run:
    start: int
    stop: int
    names: tuple[str, ...]
    books: dict[str, Account]
    scores: dict[str, np.ndarray]
    history: dict[str, np.ndarray]
    hours: list[dict]
    ceiling: list[dict]
    bound_days: list[dict]


def inputs(q: View):
    return {
        "tick": np.full(len(q.ids), q.tick, dtype=np.int64),
        "asset": q.ids.astype(np.int32),
        "price": q.price[q.ids],
        "day": q.day[q.ids],
        "hour": q.hour[q.ids],
        "beta": q.beta,
        "factors": q.x,
    }


def labels(z: Observation):
    return {"change": z.change, "net": z.net, "filled": z.filled.astype(float)}


def targets(q: View, e: Estimates, carry: np.ndarray):
    liquid = q.ids[np.argsort(-q.day[q.ids], kind="stable")[:9]]
    return {
        "analog": e.order,
        "stress": e.order,
        "hourly": e.order,
        "forced": e.forced,
        "liquid": liquid,
        "carry": carry,
    }


def scored(q: View, e: Estimates, picks):
    def ranks(k):
        order = picks[k]
        r = np.zeros(len(q.names), dtype=np.int8)
        r[order] = np.arange(len(order)) + 1
        return r[q.ids]

    return {
        **inputs(q),
        **{k: getattr(e, k) for k in METRICS},
        "rank": ranks("analog"),
        "carry": ranks("carry"),
        "liquid": ranks("liquid"),
        "forced": ranks("forced"),
        **{k: np.full(len(q.ids), np.nan) for k in ("change", "net", "filled")},
    }


def combine(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def replay(
    names: tuple[str, ...],
    grids: tuple[Grid, ...],
    raw: np.ndarray,
    *,
    progress=None,
    start: int = START,
    extra: dict[str, Account] | None = None,
):
    warm = start - WINDOW * HOUR
    stop = warm + len(raw)
    if (
        raw.shape != (len(raw), len(names), 7)
        or len(grids) != len(names)
        or stop <= start
        or (stop - start) % DAY
    ):
        raise ValueError("unaligned market or incomplete days")
    books = {k: Account(k, names, grids, start=start) for k in POLICIES}
    if extra:
        if set(books) & set(extra):
            raise ValueError("refusing to replace a registered policy")
        books.update(extra)
    memory = Memory()
    pending: dict[int, View] = {}
    forecasts: dict[int, dict] = {}
    observed = []
    hours = []
    views = []
    grid = raw.reshape(-1, HOUR, len(names), 7)
    for t in range(start - PAST * HORIZON, stop + 1, HOUR):
        offset = t - warm
        h = offset // HOUR
        old = pending.pop(t - HORIZON, None)
        if old is not None:
            z = mature(old, raw[offset - HORIZON : offset], grids, t)
            memory.add(z, t)
            observed.append({**inputs(old), **labels(z)})
            if old.tick >= start:
                forecasts[old.tick].update(labels(z))
        if t == stop:
            break
        q = features(t, names, grid[h - LENGTH : h])
        pending[t] = q
        if t < start:
            continue
        if progress and (t - start) % DAY == 0:
            progress(t)
        e = memory.predict(q)
        picks = targets(q, e, strength(q, grid[h - WINDOW : h]))
        forecasts[t] = scored(q, e, picks)
        hours.append(
            {
                "tick": t,
                "msk": stamp(t),
                "universe": len(names),
                "price_count": int(np.isfinite(q.price).sum()),
                "eligible": len(q.ids),
                "estimated": int(np.isfinite(e.up).sum()),
                "breadth": q.breadth,
                "ideas": len(e.order),
                "carry": len(picks["carry"]),
                "right_edge": int(t + HORIZON > stop),
            }
        )
        if not (t - start) % HORIZON:
            views.append(q)
        # Only here does the simulator receive the immediately following hour.
        for b in books.values():
            due = b.sleeves == 6 or (t - start) % HORIZON == 0
            desired = picks[b.policy] if due and t + HORIZON <= stop else []
            b.step(q, desired, grid[h], last=t + HOUR == stop)
    if any(not b.closed for b in books.values()) or len(hours) * HOUR != stop - start:
        raise ArithmeticError("calendar not settled")
    ceiling = [upper(q, raw[q.tick - warm : q.tick - warm + HORIZON]) for q in views]
    for k in ("analog", "liquid", "carry", "forced"):
        nav = books[k].curve
        for i, row in enumerate(ceiling):
            if nav[(i + 1) * HORIZON] > nav[i * HORIZON] * (1 + row["net"]) + 1e-7:
                raise ArithmeticError("portfolio broke the relaxed ceiling")
    return Run(
        start,
        stop,
        names,
        books,
        combine(list(forecasts.values())),
        combine(observed),
        hours,
        ceiling,
        calendar(ceiling),
    )


def group(z, mask):
    x = z["change"]
    y = z["net"]
    observed = mask & np.isfinite(x)
    use = observed & np.isfinite(z["up"])
    e = mask & np.isfinite(y) & np.isfinite(z["expected"])
    filled = e & (z["filled"] > 0)
    pred = filled & np.isfinite(z["p_win"])

    def mean(vals):
        return float(np.mean(vals)) if len(vals) else None

    return {
        "count": int(mask.sum()),
        "known": int(observed.sum()),
        "estimated": int(use.sum()),
        "up_forecast": mean(z["up"][use]),
        "up": mean(x[use] > 0.0),
        "brier": mean((z["up"][use] - (x[use] > 0.0)) ** 2),
        "inside_80": mean((z["low"][use] <= x[use]) & (x[use] <= z["high"][use])),
        "mean_change": mean(x[use]),
        "mae_median": mean(np.abs(x[use] - z["median"][use])),
        "expected": mean(z["expected"][e]),
        "actual": mean(y[e]),
        "forecast_fill": mean(z["p_fill"][e]),
        "fill": mean(z["filled"][e]),
        "filled": int(filled.sum()),
        "p_win_count": int(pred.sum()),
        "p_win": mean(z["p_win"][pred]),
        "win": mean(y[pred] > 0),
        "win_brier": mean((z["p_win"][pred] - (y[pred] > 0.0)) ** 2),
    }


def quality(run: Run):
    z = run.scores
    t = z["tick"]
    edge = t + HORIZON > run.stop
    selected = z["rank"] > 0
    due = (t - run.start) % HORIZON == 0
    if (
        np.any(np.isfinite(z["change"][edge]))
        or np.any(z["times"] > t[:, None] - HORIZON)
        or not np.array_equal(np.isnan(z["net"]), edge)
        or len(t) != sum(h["eligible"] for h in run.hours)
    ):
        raise ArithmeticError("outcome clock error")
    coverage = [h["eligible"] for h in run.hours]
    return {
        "all": group(z, t >= run.start),
        "screened": group(z, selected),
        "scheduled": group(z, due),
        "scheduled_selection": group(z, selected & due),
        "other": group(z, due & ~selected),
        "hours": len(coverage),
        "eligible_assets": len(np.unique(z["asset"])),
        "market_size": len(run.names),
        "eligible_per_hour": [min(coverage), float(np.median(coverage)), max(coverage)],
        "right_edge": int(edge.sum()),
        "missing_close": int((~edge & ~np.isfinite(z["change"])).sum()),
    }


def export(dest: Path, run: Run, receipts: dict):
    d = _root(dest.parent, dest.name)
    if d.exists() and any(d.iterdir()):
        raise ValueError("use a new output folder")
    d.mkdir(parents=True, exist_ok=True)
    reports = {k: b.summary() for k, b in run.books.items()}
    results = quality(run)
    for label in ("days", "deals", "orders", "fills"):
        rows = [
            {**z, "policy": k} for k, b in run.books.items() for z in getattr(b, label)
        ]
        write_rows(d / (label + ".csv"), rows, tuple(rows[0]) if rows else ("policy",))
    write_rows(d / "hours.csv", run.hours)
    write_rows(d / "bounds.csv", run.ceiling)
    write_rows(d / "bound_days.csv", run.bound_days)
    meta = {
        "names": np.array(run.names, dtype=str),
        "factor_names": np.array(FACTORS, dtype=str),
    }
    safe_npz(d / "forecasts.npz", **run.scores, **meta)
    safe_npz(d / "training.npz", **run.history, **meta)
    safe_npz(d / "equity.npz", **{k: np.asarray(b.curve) for k, b in run.books.items()})
    _save(d / "sources.json", receipts)
    bounds: dict = {"days": len(run.bound_days)}
    for field in ("net", "free", "market", "market_free"):
        values = [z[field] for z in run.bound_days]
        bounds[field] = {
            "below": sum(r < 0.05 for r in values),
            "min": min(values),
            "median": float(np.median(values)),
            "max": max(values),
        }
    files = receipts["market"].values()
    doc = {
        "venue": "OKX spot",
        "currency": "USDT",
        "start": AMOUNT,
        "first": stamp(run.start),
        "stop": stamp(run.stop),
        "source": {
            "pairs": len(files),
            "rows": sum(m["rows"] for m in files),
            "inactive": sum(m["inactive"] for m in files),
            "pages": sum(len(m["pages"]) for m in files),
            "missing": sum(m["missing"] for m in files),
        },
        "quality": results,
        "bounds": bounds,
        "accounts": reports,
        "sha256": {p.name: file_hash(p) for p in sorted(d.iterdir())},
    }
    _save(d / "summary.json", doc)
    return doc


def study(root: Path, receipt: Path, dest: Path):
    names, grids, raw, ledger = load_history(root, receipt)
    if len(raw) != STOP - WARM:
        raise ValueError("clock length")
    run = replay(
        names, grids, raw, progress=lambda t: print("OKX", stamp(t), flush=True)
    )
    return export(dest, run, ledger)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("receipts", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = study(a.cache, a.receipts, a.output)
    for k, b in doc["accounts"].items():
        print(k, b["final"], b["hit"], b["orders"], b["bought"], b["drawdown"])
    print(doc["bounds"])


if __name__ == "__main__":
    main()

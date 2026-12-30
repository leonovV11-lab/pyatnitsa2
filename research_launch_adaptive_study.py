"""Offline, chronological 30-minute OKX study. No account or network activity.

Usage: python research_launch_adaptive_study.py O V20_ROOT ADDED_DATA DEST
Times are integer 5-minute intervals from the Unix epoch. The opening cutoff
is inclusive, the observation stop exclusive. A forecast is stored even if
there was no portfolio order or its horizon extends beyond the study.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_launch_adaptive_book import POLICIES, Book
from research_launch_adaptive_data import CLOCKS, WARM_COUNT, calendar, history
from research_launch_adaptive_features import FACTORS, LIFE, LOOKBACK, STEP, View, view
from research_launch_adaptive_fit import (
    COLUMNS,
    REFIT,
    TRAIN,
    Model,
    fit,
    forecast,
    split,
)
from research_launch_adaptive_label import Observation, observe
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_day_study import file_hash, write_rows
from research_launch_okx_book import AMOUNT
from research_launch_okx_fills import Grid
from research_launch_panel import safe_npz

LABELS = ("net", "change", "fill", "trigger", "last", "left", "trailing", "paid_end")


@dataclass
class Study:
    start: int
    stop: int
    names: tuple[str, ...]
    cuts: list[dict]
    scores: dict[str, np.ndarray]
    train: dict[str, np.ndarray]
    model: dict[str, np.ndarray]
    books: dict[str, Book]


def inputs(q: View):
    return {
        "tick": np.full(len(q.ids), q.tick, dtype=np.int64),
        "asset": q.ids.astype(np.int16),
        "price": q.price,
        "hour": q.hour,
        "limit": q.limit,
        "trail": q.trail,
        "beta": q.beta,
        "x": q.x,
    }


def labels(obs: Observation):
    return {k: getattr(obs, k) for k in LABELS}


def pack(rows: list[dict]):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def snapshot(t: int, m: Model | None):
    f = len(FACTORS) + 1
    n = len(COLUMNS)
    return {
        "tick": t,
        "window": np.array([(h.start, h.stop) for h in split(t)], dtype=np.int64),
        "counts": m.counts if m else np.zeros((3, 3), dtype=np.int64),
        "coefficients": m.weights if m else np.full((2, f, n), np.nan),
        "adjust": m.adjust if m else np.full(n, np.nan),
        "residual": m.residual if m else np.full(3, np.nan),
    }


def run(
    start: int,
    names: tuple[str, ...],
    grids: tuple[Grid, ...],
    raw: np.ndarray,
    *,
    progress=None,
):
    warm = start - WARM_COUNT
    stop = warm + len(raw)
    if (
        start >= stop
        or (stop - start) % DAY
        or WARM_COUNT < TRAIN + LOOKBACK
        or raw.shape != (len(raw), len(names), 7)
        or len(grids) != len(names)
    ):
        raise ValueError("unaligned historical sample")
    books = {k: Book(k, names, grids, start, stop) for k in POLICIES}
    pending: dict[int, View] = {}
    observations: dict[int, Observation] = {}
    training = []
    forecasts = {}
    cuts = []
    models = []
    model = None
    refit = start
    for t in range(start - TRAIN, stop + 1, STEP):
        r = t - warm
        old = pending.pop(t - LIFE, None)
        if old is not None:
            obs = observe(old, grids, raw[r - LIFE : r], t)
            observations[old.tick] = obs
            if old.tick >= start:
                forecasts[old.tick].update(labels(obs))
            else:
                training.append({**inputs(old), **labels(obs)})
        if t == stop:
            break
        q = view(t, names, raw[r - LOOKBACK : r])
        pending[t] = q
        if t < start:
            continue
        if (t - start) % REFIT == 0:
            for aged in list(observations):
                if aged < t - TRAIN:
                    del observations[aged]
            model = fit(t, observations)
            refit = t
            models.append(snapshot(t, model))
        if progress and (t - start) % DAY == 0:
            progress(t)
        pred = forecast(q, model)
        forecasts[t] = {
            **inputs(q),
            **pred,
            "refit": np.full(len(q.ids), refit, dtype=np.int64),
        }
        cuts.append(
            {
                "tick": t,
                "msk": stamp(t),
                "listed": len(names),
                "seen": q.seen,
                "eligible": len(q.ids),
                "breadth": q.breadth,
                "refit": refit,
                "fitted": int(model is not None),
                "ranked": int((pred["rank"] > 0).sum()),
                "edge": int(t + LIFE > stop),
            }
        )
        # Only the fill simulator may see the following 30 minutes.
        for b in books.values():
            b.step(q, pred, raw[r : r + STEP])
    for t, q in pending.items():
        if t + LIFE <= stop:
            raise ArithmeticError("unresolved close")
        for name in LABELS:
            if name in ("trigger", "last", "trailing", "left"):
                forecasts[t][name] = np.full(len(q.ids), -1, dtype=np.int64)
            else:
                forecasts[t][name] = np.full(len(q.ids), np.nan)
    scores = pack(list(forecasts.values()))
    if (
        len(cuts) * STEP != stop - start
        or len(training) * STEP != TRAIN
        or np.any(np.isfinite(scores["net"][scores["tick"] + LIFE > stop]))
        or np.any(scores["tick"] < scores["refit"])
        or np.any(scores["tick"] - scores["refit"] >= REFIT)
    ):
        raise ArithmeticError("forecast clock")
    saved = {k: np.stack([m[k] for m in models]) for k in models[0]}
    return Study(start, stop, names, cuts, scores, pack(training), saved, books)


def mean(x):
    return float(np.mean(x)) if len(x) else None


def group(z, mask, stop):
    edge = mask & (z["tick"] + LIFE > stop)
    known = mask & np.isfinite(z["change"])
    valid = known & np.isfinite(z["expected"])
    bought = valid & (z["fill"] == 1)
    p = z["up"][valid]
    r = z["change"][valid]
    win = z["net"][bought] > 0
    w = z["p_win"][bought]
    return {
        "count": int(mask.sum()),
        "known": int(known.sum()),
        "estimated": int(valid.sum()),
        "edge": int(edge.sum()),
        "gap": int((mask & ~edge & ~known).sum()),
        "unpaid_final": int((valid & (z["paid_end"] == 0)).sum()),
        "up_forecast": mean(p),
        "up": mean(r > 0),
        "brier": mean((p - (r > 0)) ** 2),
        "mean_change": mean(r),
        "mae_median": mean(abs(r - z["median"][valid])),
        "inside_80": mean((r >= z["low"][valid]) & (r <= z["high"][valid])),
        "expected": mean(z["expected"][valid]),
        "actual": mean(z["net"][valid]),
        "p_fill": mean(z["p_fill"][valid]),
        "fill": mean(z["fill"][valid]),
        "filled": int(bought.sum()),
        "p_win": mean(w),
        "win": mean(win),
        "win_brier": mean((w - win) ** 2),
    }


def performance(b: Book, z):
    # This is a comparison with the particular policy's actual closed trades.
    # The strictly comparable fixed-horizon forecast evaluation is in group().
    n = len(b.names)
    keys = z["tick"].astype(np.int64) * n + z["asset"]
    ask = np.asarray(
        [int(r["tick"]) * n + b.names.index(r["symbol"][:-5]) for r in b.orders],
        dtype=np.int64,
    )
    pos = np.searchsorted(keys, ask)
    if (
        (pos >= len(keys)).any()
        or (keys[pos] != ask).any()
        or (np.diff(keys) <= 0).any()
    ):
        raise ValueError("missing or repeated order forecast")
    valid = (
        (z["tick"][pos] + LIFE <= b.stop)
        & np.isfinite(z["net"][pos])
        & np.isfinite(z["change"][pos])
    )
    active = [r for r, v in zip(b.orders, valid, strict=True) if v]
    filled = {r["order"]: r["pnl"] for r in b.deals}
    pairs = [
        (r["p_win"], float(filled[r["order"]] > 0))
        for r in active
        if r["order"] in filled
    ]
    return {
        "eligible_orders": len(active),
        "estimated_fill": mean([r["p_fill"] for r in active]),
        "actual_fill": mean([int(r["status"] == "bought") for r in active]),
        "estimated_win": mean([p for p, _ in pairs]),
        "actual_win": mean([x for _, x in pairs]),
        "win_brier": mean([(p - x) ** 2 for p, x in pairs]),
        "resolved": len(pairs),
        "truncated_candidates": sum(r["tick"] + LIFE > b.stop for r in b.orders),
    }


def metrics(s: Study):
    z = s.scores
    selected = z["rank"] > 0
    trial = z["tick"] >= s.start
    counts = [r["eligible"] for r in s.cuts]
    if sum(counts) != len(z["tick"]):
        raise ArithmeticError("selection rows")
    return {
        "all": group(z, trial, s.stop),
        "selected": group(z, selected, s.stop),
        "others": group(z, ~selected, s.stop),
        "slices": len(counts),
        "assets": len(np.unique(z["asset"])),
        "after_filter": [min(counts), float(np.median(counts)), max(counts)],
        "accounts": {k: performance(b, z) for k, b in s.books.items()},
    }


def export(path: Path, s: Study, records: dict, series: str):
    out = _root(path.parent, path.name)
    if out.exists() and any(out.iterdir()):
        raise ValueError("use new output folder")
    accounts = {k: b.summary() for k, b in s.books.items()}
    quality = metrics(s)
    out.mkdir(parents=True, exist_ok=True)
    for field in ("orders", "fills", "exits", "deals", "days", "inventory"):
        rows = []
        for k, b in s.books.items():
            items = b.inventory() if field == "inventory" else getattr(b, field)
            rows.extend({"policy": k, **r} for r in items)
        write_rows(out / (field + ".csv"), rows, None if rows else ("policy",))
    write_rows(out / "cuts.csv", s.cuts)
    meta = {
        "names": np.asarray(s.names, dtype=str),
        "factors": np.asarray(FACTORS, dtype=str),
    }
    safe_npz(out / "forecasts.npz", **meta, **s.scores)
    safe_npz(out / "training.npz", **meta, **s.train)
    safe_npz(out / "models.npz", **s.model, columns=np.asarray(COLUMNS, dtype=str))
    safe_npz(out / "equity.npz", **{k: np.asarray(b.curve) for k, b in s.books.items()})
    _save(out / "sources.json", records)
    md = records["market"].values()
    doc = {
        "venue": "OKX spot",
        "series": series,
        "first": stamp(s.start),
        "stop": stamp(s.stop),
        "start": AMOUNT,
        "pairs": len(s.names),
        "primary": "adaptive",
        "source": {k: sum(r[k] for r in md) for k in ("rows", "inactive", "missing")},
        "quality": quality,
        "accounts": accounts,
        "sha256": {p.name: file_hash(p) for p in sorted(out.iterdir())},
    }
    _save(out / "summary.json", doc)
    return doc


def replay(series: str, primary: Path, cache: Path, out: Path):
    names, grids, raw, records = history(series, primary, cache)
    warm, start, stop = calendar(series)
    if len(raw) != stop - warm:
        raise ValueError("calendar length")
    s = run(
        start, names, grids, raw, progress=lambda t: print(series, stamp(t), flush=True)
    )
    if s.stop != stop:
        raise ArithmeticError("truncated time series")
    doc = export(out, s, records, series)
    print(series, doc["quality"]["all"]["count"], doc["quality"]["all"]["known"])
    for k, b in doc["accounts"].items():
        print(k, b["orders"], b["bought"], b["final"], b["hit"], b["drawdown"])
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=CLOCKS)
    for k in ("primary", "cache", "out"):
        p.add_argument(k, type=Path)
    replay(**vars(p.parse_args()))


if __name__ == "__main__":
    main()

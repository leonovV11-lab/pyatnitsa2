"""Offline all-USDT Binance spot replay, see CROSSSPOT_PROTOCOL.md."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import Counter, deque
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np

from research_crossspot_book import Candidate, portfolio, run_daily
from research_crossspot_data import MINUTES, MONTHS, load_asset, symbols
from research_crossspot_signals import (
    END,
    EPOCH,
    START,
    Census,
    Forecast,
    Idea,
    Realised,
    asset_features,
    events,
    path,
)
from research_pressure_study import checksums, write_json


def write_table(p: Path, rows: Iterable[dict], columns: list[str]) -> None:
    """Write the schema even for zero admissions. Gzip timestamps are fixed."""
    with p.open("xb") as raw:
        target = (
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=3, mtime=0)
            if p.suffix == ".gz"
            else raw
        )
        with io.TextIOWrapper(target, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def batches(names: tuple[str, ...], loader: Callable[[str], np.ndarray], workers: int):
    """Bound memory on desktops. A completed catalog-wide pass precedes any comparisons."""
    if workers not in (1, 2, 3, 4):
        raise ValueError("expected one to four readers")
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for s in names:
            pending.append((s, pool.submit(loader, s)))
            if len(pending) >= workers:
                asset, future = pending.popleft()
                yield asset, future.result()
        while pending:
            asset, future = pending.popleft()
            yield asset, future.result()


def build(
    names: tuple[str, ...],
    loader: Callable[[str], np.ndarray],
    size: int,
    end: int,
    *,
    workers: int = 2,
):
    """Two passes with the exact same symbols and bytes in both."""
    if len(set(names)) != len(names) or not names or end > EPOCH + 60 * size:
        raise ValueError("invalid market panel")
    names = tuple(sorted(names))
    census = Census(size)
    inputs = {}
    for i, (asset, x) in enumerate(batches(names, loader, workers), 1):
        inputs[asset] = sha256(np.ascontiguousarray(x)).hexdigest()
        census.add(asset_features(x))
        if i % 50 == 0:
            print("clock", i, len(names), flush=True)
    rows: list[tuple[Idea, Realised]] = []
    counts = []
    for i, (asset, x) in enumerate(batches(names, loader, workers), 1):
        if sha256(np.ascontiguousarray(x)).hexdigest() != inputs[asset]:
            raise ValueError("asset changed during scan")
        features = asset_features(x)
        found = events(asset, features, census, end)
        start_index = max(0, (START - EPOCH) // 60 - 1)
        stop_index = (end - EPOCH) // 60 - 1
        region = slice(start_index, stop_index)
        counts.append(
            {
                "asset": asset,
                "observed": int(features.exists[region].sum()),
                "comparable": int(features.ready[region].sum()),
                "ideas": sum(e.stamp >= START for e in found),
                "grid_sha256": inputs[asset],
            }
        )
        rows.extend((idea, path(idea, x, end)) for idea in found)
        if i % 50 == 0:
            print("labels", i, len(names), len(rows), flush=True)
    return census, rows, counts


def quality(data: list[Candidate]) -> dict:
    filled = [c for c in data if c.outcome.filled]
    scored = [c for c in filled if c.forecast.p_win is not None]
    result = {
        "count": len(data),
        "executed": len(filled),
        "scored": len(scored),
        "reasons": dict(Counter(c.outcome.status for c in data)),
        "positive_before_costs": sum(c.outcome.gross > 0 for c in filled),
        "positive_after_costs": sum(c.outcome.net > 0 for c in filled),
    }
    if not scored:
        return result

    def score(kind: str, actual: str) -> dict:
        predictions = np.array([getattr(c.forecast, kind) for c in scored], dtype=float)
        outcomes = np.array(
            [getattr(c.outcome, actual) > 0 for c in scored], dtype=float
        )
        return {
            "mean_forecast": float(predictions.mean()),
            "actual": float(outcomes.mean()),
            "brier": float(((predictions - outcomes) ** 2).mean()),
        }

    return {
        **result,
        "price_up_to_exit": score("p_up", "gross"),
        "net_win": score("p_win", "net"),
        "mean_net": fmean(c.outcome.net for c in scored),
    }


def acquire(root: Path):
    """Require archived verification and recheck each source against its attested digest."""
    report = json.loads((root / "verification.json").read_text(encoding="utf-8"))
    if (
        report["ok"] is not True
        or report["unverified_rows"]
        or report["minutes"] != MINUTES
        or report["start_ms"] != 1000 * EPOCH
    ):
        raise ValueError("incomplete verification")
    for name in ("index", "download"):
        if (
            sha256((root / (name + ".json")).read_bytes()).hexdigest()
            != report[name + "_sha256"]
        ):
            raise ValueError("archive inventory changed")
    names = symbols(root)
    if len(names) != report["symbols_available"]:
        raise ValueError("symbol mismatch")
    signature = sha256()
    for symbol in names:
        for month in MONTHS:
            name = f"{symbol}-1m-{month}.zip"
            p = root / name
            row = report["files"][name]
            if not p.exists() and row["status"] == "absent":
                continue
            if not p.is_file() or p.stat().st_size > 8_000_000:
                raise ValueError("missing or invalid ZIP")
            digest = sha256(p.read_bytes()).hexdigest()
            if row["status"] != "available" or digest != row["sha256"]:
                raise ValueError("unverified archive")
            signature.update(f"{digest}  {name}\n".encode())
    if signature.hexdigest() != report["manifest_sha256"]:
        raise ValueError("changed inputs")
    return names, report


def write_book(out: Path, name: str, book):
    target = out / name
    target.mkdir()
    columns = [
        "stamp",
        "start_nav",
        "end_nav",
        "pnl",
        "return_pct",
        "entries",
        "open",
        "drawdown_pct",
        "hit",
    ]
    write_table(target / "days.csv", book.days, columns)
    write_table(target / "weeks.csv", book.weeks, columns)
    write_table(
        target / "trades.csv",
        book.trades,
        [
            "asset",
            "stamp",
            "entry_at",
            "exit_at",
            "exit",
            "quantity",
            "buy_mid",
            "sell_mid",
            "cost",
            "gross",
            "fees",
            "impact",
            "pnl",
            "net_pct",
            "p_win",
            "expected",
        ],
    )
    np.savez_compressed(
        target / "clock.npz", nav=book.nav, cash=book.cash, active=book.active
    )


def write_ideas(out: Path, items: list[Candidate], modes: dict):
    forecast_cols = [f.name for cls in (Idea, Forecast) for f in fields(cls)] + [
        "accepted"
    ]
    write_table(
        out / "forecasts.csv.gz",
        (
            {**asdict(c.idea), **asdict(c.forecast), "accepted": c.forecast.accepted}
            for c in items
        ),
        forecast_cols,
    )

    def outcomes():
        for j, c in enumerate(items):
            p = c.outcome
            yield {
                "asset": c.idea.asset,
                "stamp": c.idea.stamp,
                "status": p.status,
                "entry_at": p.entry_at or None,
                "exit_at": p.exit_at or None,
                "raw_buy": p.raw_buy or None,
                "raw_sell": p.raw_sell if p.filled else None,
                "gross": p.gross if p.filled else None,
                "net": p.net if p.filled else None,
                **{key: v.states[j] for key, v in modes.items()},
            }

    write_table(
        out / "outcomes.csv.gz",
        outcomes(),
        [
            "asset",
            "stamp",
            "status",
            "entry_at",
            "exit_at",
            "raw_buy",
            "raw_sell",
            "gross",
            "net",
            "primary",
            "ungated",
        ],
    )


def study(root: Path, out: Path, workers: int = 2):
    if out.exists():
        raise ValueError("use a new directory to preserve prior results")
    names, report = acquire(root)
    out.mkdir(parents=True)
    census, rows, counts = build(
        names, lambda name: load_asset(root, name), MINUTES, END, workers=workers
    )
    if not np.array_equal(census.listed, np.asarray(report["coverage"]["observed"])):
        raise ValueError("incomplete per-minute population")
    items, models = run_daily(rows)
    del rows
    hits = Counter(c.idea.stamp for c in items)
    a, b = (START - EPOCH) // 60 - 1, (END - EPOCH) // 60 - 1
    if (
        sum(c["ideas"] for c in counts) != len(items)
        or sum(c["comparable"] for c in counts) != census.ready[a:b].sum()
    ):
        raise ArithmeticError("incomplete panel")
    panel = {
        "start": START,
        "end": END,
        "minutes": b - a,
        "assets": len(names),
        "present_symbols": sum(c["observed"] > 0 for c in counts),
        "total_bars": int(census.listed[a:b].sum()),
        "comparable_bars": int(census.ready[a:b].sum()),
        "min_comparable": int(census.ready[a:b].min()),
        "median_comparable": float(np.median(census.ready[a:b])),
        "max_comparable": int(census.ready[a:b].max()),
        "active_minutes": len(hits),
        "multi_idea_minutes": sum(n > 1 for n in hits.values()),
        "max_ideas": max(hits.values(), default=0),
        "admitted": sum(
            c.forecast.accepted and c.idea.stamp + 60 < END - 31 * 60 for c in items
        ),
        "admitted_groups": sum(m["accepted"] for m in models),
    }
    write_table(out / "assets.csv", counts, list(counts[0]))
    write_table(
        out / "coverage.csv.gz",
        (
            {
                "stamp": EPOCH + 60 * (i + 1),
                "observed": census.listed[i],
                "comparable": census.ready[i],
                "rising": census.rising[i],
                "ideas": hits[EPOCH + 60 * (i + 1)],
            }
            for i in range(a, b)
        ),
        ["stamp", "observed", "comparable", "rising", "ideas"],
    )
    write_table(out / "training.csv", models, list(models[0]))
    print("portfolios", len(items), flush=True)
    modes = {
        name: portfolio(items, gate=gate)
        for name, gate in (("primary", True), ("ungated", False))
    }
    for name, book in modes.items():
        book.summary["selected_quality"] = quality(
            [items[i] for i, s in enumerate(book.states) if s == "bought"]
        )
        write_book(out, name, book)
    write_ideas(out, items, modes)
    result = {
        "archive": {k: v for k, v in report.items() if k not in ("coverage", "files")},
        "panel": panel,
        "quality": quality(items),
        "modes": {k: b.summary for k, b in modes.items()},
        "cash": {"return_pct": 0.0, "wins_5pct": 0},
    }
    write_json(out / "summary.json", result)
    write_json(out / "hashes.json", checksums(out))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    opt = parser.parse_args()
    print(json.dumps(study(opt.data, opt.out, opt.workers), allow_nan=False))

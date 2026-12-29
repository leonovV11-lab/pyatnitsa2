"""V19 carry test, strictly historical. Defaults to offline source packets.

python research_launch_carry_study.py D CACHE OUT --recent V6/raw
All decisions use only the shared completed history. Raw outcomes are
labelled after all account journals have closed. No live bot dependencies.
"""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import numpy as np

from research_launch_carry_book import POLICIES, START, Book
from research_launch_carry_market import SAMPLES, Span, history
from research_launch_carry_quality import Tape, compare
from research_launch_carry_rank import HOURS, History, restricted, screened
from research_launch_carry_source import DIGEST
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY, INDEX_SHA
from research_launch_day_study import file_hash, write_rows
from research_launch_panel import safe_npz


def replay(span: Span, names: tuple[str, ...], bars, progress=None):
    if span.stop <= span.start or (span.stop - span.start) % DAY:
        raise ValueError("full MSK days required")
    books = {p: Book(p, span.start) for p in POLICIES}
    tape = Tape(span.start, names)
    state = History(names)
    expected = span.warm
    for tick, hour in bars:
        if tick != expected or tick >= span.stop:
            raise ValueError("incomplete or excess clock")
        if tick >= span.start:
            view = state.snapshot(tick)
            clean = screened(view)
            tape.add(view, clean)
            for p, b in books.items():
                b.step(
                    clean if p == "screened" else view,
                    hour,
                    last=tick + HOURS == span.stop,
                )
            if progress and (tick - span.start) % DAY == 0:
                progress(tick)
        state.observe(tick, hour)
        expected += HOURS
    if expected != span.stop:
        raise ValueError("truncated history")
    rows, hours = tape.seal(state.snapshot(span.stop).price)
    if any(
        not b.closed or b.held or len(b.days) * DAY != span.stop - span.start
        for b in books.values()
    ):
        raise ArithmeticError("incomplete liquidation")
    return books, rows, hours


def account(b: Book):
    if not b.closed or not b.days or b.held or len(b.deals) != b.opens:
        raise ValueError("account still active")
    days = b.days
    final = b.cash
    values = np.asarray(b.curve)
    x = np.array([d["fraction"] for d in days])
    pnl = final - START
    if (
        not all(
            abs(amount - pnl) < 1e-7
            for amount in (
                math.fsum(d["pnl"] for d in b.deals),
                math.fsum(d["pnl"] for d in days),
                math.fsum(f["change"] for f in b.fills),
                b.gross - b.fee - b.impact,
                b.realized,
                float((np.prod(x + 1) - 1) * START),
            )
        )
        or len(values) != len(days) * DAY + 1
        or abs(values[-1] - final) > 1e-7
    ):
        raise ArithmeticError("fills, days, signals and cash diverged")
    affected = [q for q in b.deals if restricted(q["symbol"])]
    gross_daily = np.array([d["gross"] / d["start"] for d in days])
    return {
        "days": len(days),
        "final": final,
        "pnl": pnl,
        "total": pnl / START,
        "hit": sum(d["hit"] for d in days),
        "gross_hit": int((gross_daily >= 0.05).sum()),
        "touch": sum(d["high"] >= 0.05 for d in days),
        "best": float(x.max()),
        "worst": float(x.min()),
        "best_date": days[int(x.argmax())]["date"],
        "worst_date": days[int(x.argmin())]["date"],
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "drawdown": float((values / np.maximum.accumulate(values) - 1).min()),
        "up": int((x > 0).sum()),
        "flat": int((x == 0).sum()),
        "down": int((x < 0).sum()),
        "empty": sum(d["peak_open"] == d["parts"] == 0 for d in days),
        "overnight": sum(d["open"] > 0 for d in days),
        "peak_open": max(d["peak_open"] for d in days),
        "max_stale_minutes": max(d["max_stale_minutes"] for d in days),
        "signals": len(b.orders),
        "skipped": b.blocked,
        "bought": b.opens,
        "won": sum(x["pnl"] > 0 for x in b.deals),
        "partial": sum(x["partial"] for x in b.orders),
        "parts": len(b.fills),
        "writeoffs": sum(q["writeoff"] > 0 for q in b.deals),
        "median_minutes": float(np.median([q["minutes"] for q in b.deals]))
        if b.deals
        else None,
        "symbols": len({d["symbol"] for d in b.deals}),
        "turnover": b.turnover,
        "gross": b.gross,
        "fee": b.fee,
        "impact": b.impact,
        "excluded_buys": len(affected),
        "excluded_pnl": math.fsum(q["pnl"] for q in affected),
        "excluded_symbols": sorted({q["symbol"] for q in affected}),
    }


def export(dest: Path, span: Span, ledger, books, rows, hours):
    d = _root(dest.parent, dest.name)
    if d.exists() and any(d.iterdir()):
        raise ValueError("new destination required")
    d.mkdir(exist_ok=True, parents=True)
    reports = {p: account(books[p]) for p in POLICIES}
    quality = compare(hours)
    if (
        quality["forecasts"] != len(rows["tick"])
        or quality["labels"] != int(np.isfinite(rows["ret24"]).sum())
        or reports["screened"]["excluded_buys"] != 0
    ):
        raise ArithmeticError("missed forecast or invalid screened basket")
    for key in ("days", "deals", "orders", "fills"):
        values = [r for b in books.values() for r in getattr(b, key)]
        write_rows(
            d / (key + ".csv"), values, tuple(values[0]) if values else ("policy",)
        )
    write_rows(d / "hours.csv", hours)
    _save(d / "sources.json", ledger)
    safe_npz(d / "forecasts.npz", **rows)
    safe_npz(d / "equity.npz", **{k: np.array(b.curve) for k, b in books.items()})
    result = {
        "first": stamp(span.start),
        "stop": stamp(span.stop),
        "venue": "Binance spot",
        "start": START,
        "currency": "USDT",
        "index_digests": {**DIGEST, "recent": INDEX_SHA},
        "volume": {
            "symbols": len(rows["names"]),
            "observed": len(np.unique(rows["asset"])),
            "archives": sum(map(len, ledger.values())),
            "candles": sum(i["rows"] for m in ledger.values() for i in m.values()),
        },
        "accounts": reports,
        "quality": quality,
        "sha256": {f.name: file_hash(f) for f in sorted(d.iterdir())},
    }
    _save(d / "summary.json", result)
    return result


def study(
    key: str, cache: Path, destination: Path, recent: Path | None, *, online=False
):
    folder = _root(destination, key)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("choose a fresh output directory")
    destination.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination).free < 300_000_000:
        raise OSError("insufficient storage")
    ledger = {}
    names, bars = history(key, cache, recent, ledger, online=online)

    def progress(t):
        if (t - SAMPLES[key].start) % (14 * DAY) == 0:
            print(key, stamp(t), flush=True)

    books, rows, hours = replay(SAMPLES[key], names, bars, progress)
    return export(folder, SAMPLES[key], ledger, books, rows, hours)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=tuple(SAMPLES))
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--recent", type=Path, help="folder of recent monthly archives (V6/raw)"
    )
    p.add_argument(
        "--online",
        action="store_true",
        help="read missing May–Nov 2026 files through the public archive",
    )
    args = p.parse_args()
    info = study(args.series, args.cache, args.output, args.recent, online=args.online)
    print(args.series, info["accounts"]["carry"])


if __name__ == "__main__":
    main()

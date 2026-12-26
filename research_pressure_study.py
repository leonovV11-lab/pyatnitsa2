"""One frozen historical replay. No hyperparameter search, network or broker client."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from pressure_policy import FEE, HORIZON, IMPACT, STEP, WEEK
from research_pressure_book import Book, Mode, drawdown, replay
from research_pressure_data import DATA_START, END, START, Market, events, market_panel
from research_pressure_execution import Costs
from research_pressure_metrics import study_diagnostics, summarize
from research_pressure_model import BLOCKS, build_panel, fit


def write_json(path: Path, obj) -> None:
    path.write_text(
        json.dumps(obj, allow_nan=False, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_rows(path: Path, rows: list[dict], fallback: str):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(
            out, fieldnames=list(rows[0]) if rows else fallback.split()
        )
        writer.writeheader()
        writer.writerows(rows)


def store_book(root: Path, book: Book):
    root.mkdir(exist_ok=True)
    write_rows(
        root / "trades.csv",
        book.trades,
        "asset stamp entry_at quantity paid cost risk gross fees impact pnl exit_at reason",
    )
    write_rows(
        root / "fills.csv",
        book.fills,
        "asset stamp at seen_at side kind quantity price fee impact cash",
    )
    write_rows(root / "attempts.csv", book.attempts, "stamp asset reason")
    write_rows(root / "weeks.csv", book.weeks, "")
    np.savez_compressed(
        root / "clock.npz", nav=book.nav, used=book.used, slots=book.slots
    )


def scenarios():
    # All alternatives are recorded, with no re-fitting and no promotion.
    for tag, gate in (("primary", True), ("raw", False)):
        yield Mode(tag, require_edge=gate)
        yield Mode(tag + "_fomc", require_edge=gate, veto=True)
        for suffix, c in (
            ("free", Costs(0.0, 0.0)),
            ("double", Costs(2 * FEE, 2 * IMPACT)),
            ("slow", Costs(delay=3)),
        ):
            yield Mode(tag + "_" + suffix, c, require_edge=gate)
    yield Mode("raw_reverse", require_edge=False, reverse=True)


def probes(pred: pd.DataFrame, table: pd.DataFrame):
    # Apply the original cohort estimates to the expanded set AT THE SAME DATE.
    # These simplified controls are comparisons, never recalibrations.
    available = pred.join(
        pd.DataFrame(
            {"week": table.week, "group": table["group"], "rank_base": table.adjusted}
        ).set_index(["week", "group"]),
        on=["week", "group"],
        validate="many_to_one",
    )
    for gate in (*BLOCKS, "peer_gate", "trend"):
        if gate in BLOCKS:
            mask = available.valid & available[[k for k in BLOCKS if k != gate]].all(
                axis=1
            )
            name = "without_" + gate
        else:
            mask = available[gate]
            name = gate
        signals = available.loc[mask].copy()
        signals["eligible"] = True
        signals["adjusted"] = signals["hour"] if gate == "trend" else signals.rank_base
        yield (Mode(name, require_edge=False), signals)


def controls(btc: Market, start: int, end: int) -> dict:
    i = (start - DATA_START) // 60
    j = (end - DATA_START) // 60
    base = btc.minute[i - 1 : j, 3]
    calendar = base[:: WEEK // 60]
    returns = calendar[1:] / calendar[:-1] - 1
    return {
        "cash": {"return_pct": 0.0, "wins_5pct": 0},
        "btc_price": {
            "return_pct": float(100 * (base[-1] / base[0] - 1)),
            "drawdown_pct": drawdown(base),
            "wins_5pct": int((returns >= 0.05).sum()),
            "weekly_pct": (returns * 100).tolist(),
        },
    }


def verify_inputs(pred: pd.DataFrame, start: int, end: int, markets: dict[str, Market]):
    if (
        len(pred) != (end - start) // STEP * len(markets)
        or pred.duplicated(["stamp", "asset"]).any()
    ):
        raise ValueError("incomplete forecast denominator")
    if not (pred.groupby("stamp").size() == len(markets)).all():
        raise ValueError("non-simultaneous forecasts")
    charged = pred[pred.admitted]
    if not (
        charged.eligible
        & (charged.stamp < end - HORIZON)
        & (charged.adjusted > 0)
        & (charged.days >= 20)
        & (charged.n >= 30)
    ).all():
        raise ArithmeticError("unexpected admission")


def checksums(path: Path) -> dict:
    result = {}
    for f in sorted(path.rglob("*")):
        if not f.is_file() or f == path / "hashes.json":
            continue
        digest = sha256()
        with f.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        result[f.relative_to(path).as_posix()] = digest.hexdigest()
    return result


def study(
    markets: dict[str, Market],
    news: tuple[int, ...],
    out: Path,
    *,
    start: int = START,
    end: int = END,
    workers: int = 4,
):
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a new output folder so previous trials remain immutable")
    out.mkdir(parents=True, exist_ok=True)
    panel = build_panel(markets, workers=workers, end=end)
    pred, labels, table = fit(panel, markets, news, start=start, end=end)
    del panel
    verify_inputs(pred, start, end, markets)
    info = {
        "start": start,
        "end": end,
        "assets": sorted(markets),
        "clocks": int(pred.stamp.nunique()),
        "rows": len(pred),
        "valid": int(pred.valid.sum()),
        "price_predictions": int(pred.p_up.notna().sum()),
        "price_observed": int(labels.actual6h.notna().sum()),
        "workers": workers,
        "eligible": int(pred.eligible.sum()),
        "admitted": int(pred.admitted.sum()),
        "event_windows": int(pred.loc[pred.event_risk, "stamp"].nunique()),
        "eligible_event": int((pred.eligible & pred.event_risk).sum()),
        "candidate_clocks": int(pred.loc[pred.eligible, "stamp"].nunique()),
        "candidate_days": int(
            ((pred.loc[pred.eligible, "stamp"] - start) // 86400).nunique()
        ),
        "candidate_assets": int(pred.loc[pred.eligible, "asset"].nunique()),
        "fill_states": {
            str(k): int(v) for k, v in labels.fill_state.value_counts().items()
        },
    }
    flags = pred.valid.copy()
    funnel = {"valid": int(flags.sum())}
    for k in BLOCKS:
        flags &= pred[k]
        funnel[k] = int(flags.sum())
    info["funnel"] = funnel
    compress = {"method": "gzip", "compresslevel": 1, "mtime": 0}
    for name, frame in (("forecasts", pred), ("outcomes", labels)):
        frame.to_csv(
            out / (name + ".csv.gz"),
            index=False,
            compression=compress,
            lineterminator="\n",
        )
    table.to_csv(out / "weekly_training.csv", index=False, lineterminator="\n")
    results = {}
    selected = {}

    def evaluate(mode: Mode, data: pd.DataFrame):
        book = replay(data, markets, mode, start=start, end=end)
        store_book(out / mode.name, book)
        stats = summarize(book)
        stats["parameters"] = asdict(mode)
        results[mode.name] = stats
        if mode.name in ("primary", "raw"):
            selected["selected_" + mode.name] = {
                (t["stamp"], t["asset"]) for t in book.trades
            }
        print(
            mode.name,
            stats["trades"],
            round(stats["return_pct"], 6),
            stats["wins_5pct"],
            flush=True,
        )

    base = pd.DataFrame(pred.loc[pred.eligible])
    for mode in scenarios():
        evaluate(mode, base)
    for mode, data in probes(pred, table):
        evaluate(mode, data)
    result = {
        "panel": info,
        "modes": results,
        "controls": controls(markets["BTC"], start, end),
    }
    write_json(out / "summary.json", result)
    write_json(out / "quality.json", study_diagnostics(pred, labels, selected))
    write_json(out / "hashes.json", checksums(out))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    study(market_panel(args.data), events(), args.output, workers=args.workers)


if __name__ == "__main__":
    main()

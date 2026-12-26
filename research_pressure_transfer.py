"""Five completed days after the weekly test. Never count a partial week."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research_pressure_book import CAPITAL, Mode, drawdown, replay
from research_pressure_data import (
    DATA_END,
    DATA_START,
    END,
    FIVE,
    MINUTE,
    Market,
    compare,
    digest,
    market_panel,
    page_array,
)
from research_pressure_fetch import EXT_END, work
from research_pressure_model import build_panel, fit
from research_pressure_study import checksums, store_book, verify_inputs, write_json


def extend(archive: Path, base: dict[str, Market]) -> tuple[dict[str, Market], dict]:
    pages: dict[tuple[str, int], list[np.ndarray]] = {
        (s, i): [] for s in base for i in (MINUTE, FIVE)
    }
    for path, sym, a, b, step in work(archive, True):
        with gzip.open(path, "rb") as source:
            pages[(sym, step)].append(page_array(json.load(source), sym, a, b, step))
    result = {}
    manifest = {}
    for s, old in base.items():
        m = np.vstack(pages[s, MINUTE])
        f = np.vstack(pages[s, FIVE])
        ok = compare(m, f)
        if (
            len(m) != (EXT_END - DATA_END) // MINUTE
            or len(f) != (EXT_END - DATA_END) // FIVE
        ):
            raise ValueError("incomplete transfer data")
        manifest[s] = {
            "minute": digest(m),
            "five": digest(f),
            "minute_count": len(m),
            "five_count": len(f),
            "disagreements": int((~ok).sum()),
            "inactive": int((m[:, 4] <= 0).sum()),
        }
        result[s] = Market(
            np.vstack((old.minute, m)),
            np.vstack((old.five, f)),
            np.r_[old.agreement, ok],
        )
    return result, manifest


def transfer(data: Path, archive: Path, out: Path):
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a new transfer folder")
    out.mkdir(parents=True, exist_ok=True)
    markets, manifest = extend(archive, market_panel(data))
    panel = build_panel(markets, end=EXT_END)
    signals, labels, table = fit(panel, markets, (), start=END, end=EXT_END)
    verify_inputs(signals, END, EXT_END, markets)
    # There is no release filter on this slice. Do not infer event coverage.
    signals = signals.drop(columns="event_risk")
    signals.to_csv(out / "forecasts.csv", index=False)
    labels.to_csv(out / "outcomes.csv", index=False)
    table.to_csv(out / "training.csv", index=False)
    signals["event_risk"] = False
    report = {
        "start": END,
        "end": EXT_END,
        "rows": len(signals),
        "eligible": int(signals.eligible.sum()),
        "admitted": int(signals.admitted.sum()),
        "weeks": 0,
        "modes": {},
    }
    for mode in (Mode("primary"), Mode("raw", require_edge=False)):
        book = replay(
            pd.DataFrame(signals.loc[signals.eligible]),
            markets,
            mode,
            start=END,
            end=EXT_END,
        )
        if book.weeks:
            raise ValueError("not a week")
        store_book(out / mode.name, book)
        report["modes"][mode.name] = {
            "trades": len(book.trades),
            "states": dict(book.states),
            "end_nav": float(book.nav[-1]),
            "start_nav": CAPITAL,
            "pnl": float(book.nav[-1] - CAPITAL),
            "drawdown_pct": drawdown(book.nav),
            "return_pct": float((book.nav[-1] / CAPITAL - 1) * 100),
        }
    btc = markets["BTC"].minute
    report["btc_price_pct"] = float(
        (btc[-1, 3] / btc[(END - DATA_START) // 60 - 1, 3] - 1) * 100
    )
    report["cash_pct"] = 0.0
    write_json(out / "manifest.json", manifest)
    write_json(out / "summary.json", report)
    write_json(out / "hashes.json", checksums(out))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(transfer(args.data, args.archive, args.out))

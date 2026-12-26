"""Independent reconciliation by cumulative cash and asset increments on every minute."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pressure_policy import HORIZON, UNIT, WEEK
from research_pressure_book import CAPITAL
from research_pressure_data import DATA_START, END, START, Market, events, market_panel
from research_pressure_execution import Costs
from research_pressure_model import build_panel, fit
from research_pressure_study import checksums

TOL = 1e-6


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_clock(
    path: Path, markets: dict[str, Market], costs: Costs, start: int, end: int
) -> dict:
    offset = (start - DATA_START) // 60
    n = (end - start) // 60
    debit = np.zeros(n)
    credits: dict[str, np.ndarray] = {}
    previous = start
    cash = CAPITAL
    with (path / "fills.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    buys = set()
    open_qty: dict[str, int] = {}
    for f in rows:
        asset = f["asset"]
        ts = int(f["at"])
        stamp = int(f["stamp"])
        seen = int(f["seen_at"])
        _require(
            start <= stamp < end - HORIZON
            and stamp <= seen <= ts < end
            and previous <= ts
            and ts % 60 == 0,
            "fill order",
        )
        _require(ts - seen >= 60 * costs.delay, "decision lag")
        previous = ts
        index = (ts - start) // 60
        candle = markets[asset].minute[index + offset]
        _require(candle[4] > 0 and candle[5] > 0, "non-traded minute")
        size = float(f["quantity"])
        units = round(size * UNIT)
        price = float(f["price"])
        fee = float(f["fee"])
        impact = float(f["impact"])
        _require(units > 0 and abs(units / UNIT - size) < 1e-12 and price > 0, "amount")
        _require(abs(size * price * costs.fee - fee) < 1e-8, "fee")
        trade = (asset, stamp)
        if f["side"] == "buy":
            _require(
                ts - stamp == 60 * costs.delay
                and open_qty.get(asset, 0) == 0
                and trade not in buys,
                "repeated buy",
            )
            _require(abs((1 + costs.impact) * candle[0] - price) < 1e-8, "entry price")
            _require(abs(impact - size * candle[0] * costs.impact) < 1e-8, "buy impact")
            buys.add(trade)
            sign = 1
        else:
            _require(
                f["side"] == "sell"
                and trade in buys
                and price <= candle[0] * (1 - costs.impact) + 1e-8,
                "exit",
            )
            _require(
                abs(impact - size * price * costs.impact / (1 - costs.impact)) < 1e-8,
                "sell impact",
            )
            sign = -1
        if asset not in credits:
            credits[asset] = np.zeros(n, dtype=np.int64)
        credits[asset][index] += sign * units
        open_qty[asset] = open_qty.get(asset, 0) + sign * units
        _require(open_qty[asset] >= 0, "negative holding")
        change = -sign * size * price - fee
        debit[index] += change
        cash += change
        _require(
            cash >= -1e-7 and abs(cash - float(f["cash"])) < TOL, "invalid balance"
        )
    account = CAPITAL + np.cumsum(debit)
    opened = np.zeros(n, dtype=np.int16)
    for asset, delta in credits.items():
        holdings = delta.cumsum()
        opened += holdings > 0
        marks = markets[asset].minute[offset : offset + n, 3]
        account += holdings / UNIT * marks * (1 - costs.fee) * (1 - costs.impact)
    result = np.r_[CAPITAL, account]
    with np.load(path / "clock.npz", allow_pickle=False) as clock:
        _require(
            np.array_equal(opened, clock["slots"][1:]) and int(opened.max()) <= 16,
            "concurrent slots",
        )
        diff = float(np.max(np.abs(result - clock["nav"])))
        _require(diff < TOL, "NAV disagreement")
    if not (end - start) % WEEK:
        with (path / "weeks.csv").open(encoding="utf-8") as source:
            weekly = list(csv.DictReader(source))
        _require(len(weekly) == (end - start) // WEEK, "omitted weeks")
        for i, w in enumerate(weekly):
            a, b = result[(i * WEEK) // 60], result[((i + 1) * WEEK) // 60]
            _require(int(w["week"]) == start + i * WEEK, "week alignment")
            _require(
                abs(float(w["end_nav"]) - b) < TOL
                and abs(float(w["start_nav"]) - a) < TOL,
                "week valuation",
            )
            _require(
                abs(float(w["return_pct"]) - (b / a - 1) * 100) < TOL, "week return"
            )
    return {
        "fills": len(rows),
        "entries": len(buys),
        "marks": len(result),
        "max_nav_error": diff,
        "end_nav": float(result[-1]),
    }


def verify_prefix(path: Path, markets: dict[str, Market]):
    cutoff = START + 26 * WEEK
    i = (cutoff - DATA_START) // 60
    short = {
        s: Market(m.minute[:i], m.five[: i // 5], m.agreement[: i // 5])
        for s, m in markets.items()
    }
    frame = build_panel(short, workers=1, end=cutoff)
    pred, _, _ = fit(frame, short, tuple(x for x in events() if x < cutoff), end=cutoff)

    # Use Python's round-trip parser for floating fields before exact equality.
    def parse(value):
        return float(value) if value else np.nan

    fields = {name: parse for name in pred.select_dtypes(include=["floating"]).columns}
    archived = pd.read_csv(path / "forecasts.csv.gz", converters=fields)
    # Exclude only the truncated run's forced six-hour no-new-entries buffer.
    sample = pd.DataFrame(pred.loc[pred.stamp < cutoff - HORIZON]).reset_index(
        drop=True
    )
    target = pd.DataFrame(archived.loc[archived.stamp < cutoff - HORIZON]).reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(sample, target, check_dtype=False, check_exact=True)
    return {
        "stop": cutoff,
        "unchanged_rows": len(sample),
        "fields": len(sample.columns),
        "single_worker": True,
    }


def verify(data: Path, output: Path):
    original = json.loads((output / "hashes.json").read_text(encoding="utf-8"))
    _require(checksums(output) == original, "files changed after study")
    markets = market_panel(data)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    modes = {}
    for name, s in summary["modes"].items():
        _require(name.isidentifier(), "invalid mode")
        costs = Costs(**s["parameters"]["costs"])
        info = verify_clock(output / name, markets, costs, START, END)
        _require(
            abs(s["end_nav"] - info["end_nav"]) < TOL
            and s["trades"] == info["entries"],
            "summary mismatch",
        )
        modes[name] = info
    return {
        "hashes": len(original),
        "clocks": modes,
        "prefix": verify_prefix(output, markets),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.result), indent=2, allow_nan=False))

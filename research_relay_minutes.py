"""Minute price checks for frozen times. Coverage gaps are never replaced with other venues."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from research_relay_cash import Cases, replay
from research_relay_study import digest, frozen_choice, load, predictions, write


def minute_map(items: list[dict], delta: int) -> dict[tuple[int, str], tuple[float, float]]:
    if delta not in (0, 60, 300):
        raise ValueError("Unregistered offset")
    marks = {}
    seen = set()
    for item in items:
        stamp, symbol = item["stamp"], item["symbol"]
        if stamp % 3600 or (stamp, symbol) in seen:
            raise ValueError("Duplicate or off-clock quote query")
        seen.add((stamp, symbol))
        periods = set()
        for when, op, high, low, close, qty, quote in item["rows"]:
            if (
                when in periods
                or not stamp <= when < stamp + 360
                or when % 60
                or not all(math.isfinite(v) for v in (op, high, low, close, qty, quote))
                or not 0 < low <= min(op, close) <= max(op, close) <= high
                or min(qty, quote) < 0
            ):
                raise ValueError("Invalid minute quote")
            periods.add(when)
            if when == stamp + delta and min(qty, quote) > 0:
                marks[stamp, symbol] = (op, quote)
    return marks


def paired(marks: dict, trades: list[dict]) -> dict:
    different = large = observations = 0
    shifts = []
    for t in trades:
        buy = marks.get((t["entry"], t["symbol"]))
        sell = marks.get((t["exit"], t["symbol"]))
        for price, raw, size in ((buy, t["open"], t["debit"]), (sell, t["close"], t["credit"])):
            if price:
                observations += 1
                different += int(price[0] != raw)
                large += int(size > 0.05 * price[1])
        if buy and sell and t["open"] > 0 and t["close"] > 0:
            shifts.append(10000.0 * (sell[0] / buy[0] - t["close"] / t["open"]))
    return {
        "observed": observations,
        "different": different,
        "large": large,
        "matched": len(shifts),
        "median_delta_bps": median(shifts) if shifts else None,
    }


def examine(data: Path, run: Path, quotes: Path) -> dict:
    info = json.loads((run / "final.json").read_bytes())
    winner = frozen_choice(data, run)
    if info["choice"] != digest(run / "choice.json") or info["bundle"] != winner.describe():
        raise ValueError("Different selection")
    panels = load(data, "test")
    z = predictions(panels, [winner])
    base = info["ledgers"]["base"]
    trades = base["trades"]
    expected = {(t[k], t["symbol"]) for t in trades for k in ("entry", "exit")}
    result = {"events": len(expected), "trades": len(trades), "venues": {}, "binance": {}}
    for venue in ("binance", "okx", "bybit"):
        items = json.loads((quotes / ("min-" + venue + ".json")).read_bytes())
        if {(v["stamp"], v["symbol"]) for v in items} != expected:
            raise ValueError("Minute data for different trading times")
        result["venues"][venue] = {}
        for sec in (0, 60, 300):
            marks = minute_map(items, sec)
            result["venues"][venue][str(sec)] = paired(marks, trades)
            if venue == "binance":
                series = replay(
                    panels, z, winner, Cases["base"], external={k: v[0] for k, v in marks.items()}
                )
                if sec == 0 and base != series:
                    raise ValueError("Hourly execution was not reproduced from minutes")
                result["binance"][str(sec)] = series
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "quotes"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write(args.run / "minutes.json", examine(args.data, args.run, args.quotes))


if __name__ == "__main__":
    main()

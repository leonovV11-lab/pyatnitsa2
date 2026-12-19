"""One-minute checks of the locked OKX orders at three manual execution delays."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from research_barrier_cash import CASES, Execution, replay
from research_barrier_data import BAR, load, snapshots
from research_barrier_grid import joined
from research_barrier_study import frozen_choice
from research_relay_minutes import paired
from research_relay_study import digest, write


def observations(items: list[dict], delay: int) -> dict[tuple[int, str], tuple[float, float]]:
    if delay not in (0, 60, 300):
        raise ValueError("Unexpected minute interval")
    marks = {}
    seen = set()
    for item in items:
        stamp, symbol = item["stamp"], item["symbol"]
        if stamp % BAR or (stamp, symbol) in seen:
            raise ValueError("Not a distinct quarter hour")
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
                raise ValueError("Invalid minute candle")
            periods.add(when)
            if when == stamp + delay and min(qty, quote) > 0:
                marks[stamp, symbol] = (op, quote)
    return marks


def examine(data: Path, run: Path, file: Path) -> dict:
    winner = frozen_choice(data, run)
    info = json.loads((run / "final.json").read_bytes())
    if (
        info["choice"] != digest(run / "choice.json")
        or info["bundle"] != winner.describe()
        or info["data"] != snapshots(data, "test")
    ):
        raise ValueError("Unexpected test source")
    panels = load(data, "test")
    z = joined(panels)
    base = info["ledgers"]["base"]
    if replay(panels, z, winner, CASES["base"]) != base:
        raise ValueError("Test ledger cannot be reproduced")
    trades = base["trades"]
    orders = defaultdict(float)
    for t in trades:
        for clock, amount in (("entry", "debit"), ("exit", "credit")):
            orders[t[clock], t["symbol"]] += t[amount]
    items = json.loads(file.read_bytes())
    if set(orders) != {(t["stamp"], t["symbol"]) for t in items}:
        raise ValueError("Wrong set of quote requests")
    result = {
        "quotes": digest(file),
        "events": len(orders),
        "trades": len(trades),
        "coverage": {},
        "ledgers": {},
    }
    for sec in (0, 60, 300):
        marks = observations(items, sec)
        check = paired(marks, trades)
        check["large_combined"] = sum(orders[key] > 0.05 * size for key, (_, size) in marks.items())
        result["coverage"][str(sec)] = check
        external = Execution(sec, {k: v[0] for k, v in marks.items()})
        ledger = replay(panels, z, winner, CASES["base"], execution=external)
        result["ledgers"][str(sec)] = ledger
        if not sec:
            result["equal"] = ledger == base
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "quotes"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write(args.run / "minutes.json", examine(args.data, args.run, args.quotes))


if __name__ == "__main__":
    main()

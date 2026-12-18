"""Falsification checks for the spot study. All analyses here are exploratory."""
import argparse
import json
import random
import sys
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path

import numpy as np

from research_spot_portfolio import (
    BUDGET,
    CASES,
    CLOSE,
    DAY,
    FILL_DELAY,
    MORNING,
    Decision,
    Tape,
    Terms,
    midnight,
    simulate,
)
from research_spot_signals import HISTORY, RULES, Screen, decisions, ranked
from research_spot_sources import FLOW, Extra, load_spot, supplementary, verify_files
from research_spot_study import PERIODS

TARGETS = ("same_clock_scale", "spot_reserve", "position_scale", "core_price_scale")
COSTS = ("base", "stress")


def take(tape: Tape, ids: tuple[int, ...]) -> Tape:
    return Tape(tape.start, tuple(tape.symbols[j] for j in ids), tuple(tape.terms[j] for j in ids),
                tape.bars[:, :, list(ids)])


def profile(ledger: dict) -> dict:
    w = ledger["weeks"]
    if any("partial_days" in row for row in w):
        raise ValueError("Partial intervals must be reported separately")
    return {
        "total": 100*(w[-1]["end_nav"]/float(BUDGET)-1),
        "drawdown": ledger["drawdown"], "buys": len(ledger["trades"]),
        "hits": sum(z["hit"] for z in w), "positive": sum(z["pct"] > 0 for z in w),
        "weeks": len(w), "cash": sum(z["exposed"] == 0 for z in w),
        "rejected": sum(z["rejects"] for z in w), "lost": sum(z["lost"] for z in w),
    }


def siblings(tape: Tape, first: int, n: int = 5) -> list[tuple[int, ...]]:
    """Construct disjoint, turnover-ranked lists from data available before the period."""
    day = tape.index(first)
    if day < HISTORY:
        raise ValueError("Incomplete history")
    frame = Screen(tape.bars[:, day-HISTORY:day], np.full(len(tape.symbols), HISTORY),
                   tape.symbols.index("BTCUSDT"))
    unseen = np.array([s not in FLOW for s in tape.symbols])
    order = ranked(frame.ids, frame.volume, frame.liquid & unseen, n*12)
    return [order[a:a+12] for a in range(0, len(order)-11, 12)]


def daily_pool(tape: Tape, first: int, end: int) -> dict[int, Decision]:
    """The same-clock rule does not require derivatives or BTC. Only use available spot histories."""
    count = len(tape.symbols)
    ids = tuple(range(count))
    dummy = Extra(ids, (), np.array([]), np.array([]), np.array([]))
    result = {}
    for i in range(tape.index(first), tape.index(end)):
        frame = Screen(tape.bars[:, i-HISTORY:i], np.full(count, HISTORY), 0)
        result[i] = frame.daily_flow(dummy)["same_clock"]
    return result


def compare_pool(tape: Tape, first: int, end: int) -> dict:
    signals = daily_pool(tape, first, end)
    answer = {"first": first, "end": end, "assets": list(tape.symbols), "results": {}}
    for case in COSTS:
        ledger = simulate(tape, first, end, RULES["same_clock_scale"], signals, CASES[case])
        ledger["summary"] = profile(ledger)
        answer["results"][case] = ledger
    return answer


def matched_controls(tape: Tape, first: int, end: int, schedules: dict) -> dict:
    without_one = {}
    for j, symbol in enumerate(tape.symbols):
        other = {i: Decision(tuple(a for a in row.buy if a != j), tuple(a for a in row.keep if a != j))
                 for i, row in schedules["same_clock_scale"].items()}
        without_one[symbol] = {case: profile(simulate(tape, first, end, RULES["same_clock_scale"], other,
                                                     CASES[case])) for case in COSTS}
    # Vary stock selection, not the daily price filter, allocation formula or costs.
    placebo = []
    for seed in range(200):
        rng = random.Random(8192+seed)
        shuffled = {i: Decision(tuple(rng.sample(row.buy, len(row.buy))), row.keep)
                    for i, row in schedules["core_price_scale"].items()}
        placebo.append(profile(simulate(tape, first, end, RULES["core_price_scale"], shuffled, CASES["base"])))
    return {"without_one": without_one, "random_price": placebo}


def groups(root: Path, tape: Tape) -> dict:
    check = {}
    ids = tuple(tape.symbols.index(s) for s in FLOW)
    sample = take(tape, ids)
    periods = {"earlier": ("2018-04-02", "2019-01-07"), **PERIODS}
    for label, dates in periods.items():
        first, end = map(midnight, dates)
        check[label] = [compare_pool(sample, first, end)]
        if label in ("test", "validation"):
            for replacements in siblings(tape, first):
                check[label].append(compare_pool(take(tape, replacements), first, end))
    first, end = map(midnight, PERIODS["test"])
    schedules = decisions(sample, first, end, supplementary(root, sample))
    return {"checks": check, "controls": matched_controls(sample, first, end, schedules)}


def alternate(tape: Tape, first: int, end: int, folder: Path) -> Tape:
    """Keep the original ranking and substitute only tradable prices, marks and lot rules.

    The first 28 days of the sizing history progressively replace the Binance
    warm-up with the venue's own closes. Never substitute a different price for a missing fill.
    """
    a, b = tape.index(first), tape.index(end)
    entries = json.loads((folder/"terms.json").read_bytes())
    all_terms = []
    bars = tape.bars.copy()
    bars[CLOSE, a:b] = np.nan
    bars[MORNING, a:b] = np.nan
    with np.load(folder/"hours.npz", allow_pickle=False) as data:
        if set(data.files) != set(tape.symbols):
            raise ValueError("Incomplete cross-market coverage")
        for j, s in enumerate(tape.symbols):
            raw = data[s]
            if (raw.ndim != 2 or raw.shape[1] != 7 or not np.isfinite(raw).all()
                    or np.any(raw[:, 0] % 3600) or np.any(np.diff(raw[:, 0]) <= 0)
                    or raw[0, 0] < first or raw[-1, 0] >= end or np.any(raw[:, 1:5] <= 0)):
                raise ValueError("Invalid hourly grid")
            t = raw[:, 0].astype(int)
            live = (raw[:, 5] > 0) & (raw[:, 6] > 0)
            for offset, field, col in ((FILL_DELAY, MORNING, 1), (DAY-3600, CLOSE, 4)):
                keep = ((t-first) % DAY == offset) & live
                index = a+(t[keep]-first)//DAY
                bars[field, index, j] = raw[keep, col]
            tick, step, low, high, floor = (D(str(z)) for z in entries[s])
            # Use a research minimum of 5 USDT when a venue has only a unit minimum.
            all_terms.append(Terms(tick, step, low, high, floor if floor else D(5)))
    return replace(tape, bars=bars, terms=tuple(all_terms))


def minute_tape(tape: Tape, source: Path, timestamps: dict[tuple[str, int], float], offset: int) -> Tape:
    """Delay only the order fills. Contemporaneous risk estimates use available morning quotes."""
    if offset not in (0, 5, 15, 30, 60):
        raise ValueError("Unsupported delay")
    bars = tape.bars.copy()
    with np.load(source, allow_pickle=False) as data:
        for j, asset in enumerate(tape.symbols):
            rows = data[asset]
            times = rows[:, 0]
            if np.any(np.diff(times) <= 0) or np.any(times % 60) or rows.shape[1] != 7:
                raise ValueError("Invalid minute series")
            for (s, t), expected in timestamps.items():
                if s != asset:
                    continue
                i = tape.index(t-FILL_DELAY)
                if expected != tape.bars[MORNING, i, j]:
                    raise ValueError("Mismatched event price")
                x = t + offset*60
                k = times.searchsorted(x)
                # If an exchange publishes an empty bar, wait for the next observed trade.
                while k < len(rows) and times[k] == x and rows[k, 5] == 0 and x < t + (offset+10)*60:
                    k += 1
                    x += 60
                if (k >= len(rows) or times[k] != x or rows[k, 1] <= 0 or rows[k, 5] <= 0
                        or not np.isfinite(rows[k]).all()):
                    raise ValueError("Missing or unavailable minute")
                if not offset and rows[k, 1] != expected:
                    raise ValueError("Unexplained minute price")
                bars[MORNING, i, j] = rows[k, 1]
    return replace(tape, bars=bars)


def events(ledger: dict) -> dict[tuple[str, int], float]:
    result = {}
    for t in ledger["trades"]:
        result[t["symbol"], t["entry"]] = t["open"]
        if t["kind"] not in ("mark", "unpriced"):
            result[t["symbol"], t["exit"]] = t["close"]
    return result


def compare_execution(root: Path, tape: Tape, venues: tuple[str, ...], minutes: bool = True) -> dict:
    first, end = map(midnight, PERIODS["test"])
    original = take(tape, tuple(tape.symbols.index(s) for s in FLOW))
    schedules = decisions(original, first, end, supplementary(root, original))
    markets = {k: alternate(original, first, end, root/k) for k in venues}
    output = {}
    for name in TARGETS:
        output[name] = {}
        for case in COSTS:
            def execute(book: Tape, key: str = name, spec: str = case) -> dict:
                ledger = simulate(book, first, end, RULES[key], schedules[key], CASES[spec])
                ledger["summary"] = profile(ledger)
                return ledger
            control = execute(original)
            scenario = {"binance": control, **{k: execute(t) for k, t in markets.items()}}
            if minutes:
                dates = events(control)
                for lag in (0, 5, 15, 30, 60):
                    other = execute(minute_tape(original, root/"minutes.npz", dates, lag))
                    if events(other).keys() != dates.keys() or (not lag and other != control):
                        raise ValueError("Execution path changed; need additional minute history")
                    scenario[f"delay_{lag}"] = other
            output[name][case] = scenario
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("task", choices=("groups", "execution"))
    args = parser.parse_args()
    plan = json.loads((args.folder/"edge-plan.json").read_bytes())
    verify_files(args.folder, plan["data"])
    tape = load_spot(args.folder)
    if args.task == "groups":
        result = groups(args.folder, tape)
    else:
        result = compare_execution(args.folder, tape, ("okx", "bybit"))
    json.dump(result, sys.stdout, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()

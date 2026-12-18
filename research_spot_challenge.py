"""Additional diagnostics for the BTC-quoted signal. Uses only public spot prices."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from research_spot_portfolio import (
    BUY_QUOTE,
    CASES,
    DAY,
    FILL_DELAY,
    MORNING,
    QUOTE,
    Decision,
    Tape,
    midnight,
    simulate,
)
from research_spot_quotes import change, extended_tape
from research_spot_replication import COSTS, alternate, profile, siblings, take
from research_spot_signals import HISTORY, RULES, Screen, members, ranked
from research_spot_sources import FLOW, load_spot
from research_spot_study import PERIODS

KEY = "same_clock_scale"


def btc_flows(tape: Tape, raw: dict[str, np.ndarray]) -> np.ndarray:
    values = np.full((tape.bars.shape[1], len(tape.symbols), 2), np.nan)
    for j, s in enumerate(tape.symbols):
        name = s[:-4]+"BTC"
        if name not in raw:
            continue
        x = raw[name]
        if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all()
                or np.any((x[:, 0]-tape.start) % DAY) or np.any(np.diff(x[:, 0]) <= 0)
                or np.any(x[:, 1] <= 0) or np.any(x[:, 2] < 0) or np.any(x[:, 2] > x[:, 1])):
            raise ValueError("Invalid BTC quote history")
        indices = ((x[:, 0]-tape.start)//DAY).astype(int)
        valid = (indices >= 0) & (indices < len(values))
        values[indices[valid], j] = x[valid, 1:]
    return values


def btc_orders(tape: Tape, quotes: np.ndarray, first: int, end: int) -> tuple[dict, dict, float]:
    """Original signal and matched price universe using USDT flow. BTC is only a regime indicator."""
    btc = tape.symbols.index("BTCUSDT")
    current = {}
    control = {}
    available = 0
    start, stop = tape.index(first), tape.index(end)
    for i in range(start, stop):
        block = tape.bars[:, i-HISTORY:i]
        frame = Screen(block, np.full(len(tape.symbols), HISTORY), btc)
        window = quotes[i-31:i]
        d = change(window)
        valid = (np.median(window[-28:, :, 0], axis=0) >= 1) & (window[-1, :, 0] >= .25) & np.isfinite(d)
        available += int(valid.sum())
        usdt = change(np.stack([block[QUOTE, -31:], block[BUY_QUOTE, -31:]], axis=-1))
        active = frame.liquid & (frame.r1 > 0) & (frame.last > frame.ma28) & valid
        keep = members(frame.ids, frame.liquid & (frame.last > frame.low20))
        for scores, target in ((d, current), (usdt, control)):
            target[i] = (Decision(ranked(frame.ids, scores, active & (scores > 0)), keep)
                         if frame.up else Decision((), ()))
    return current, control, available/(stop-start)


def later_fill(venue: Tape, first: int, end: int, source: Path, hours: int) -> Tape:
    """Replace only the execution grid; all schedules and decision timestamps stay fixed."""
    if hours not in (1, 3, 6, 12):
        raise ValueError("Not a scheduled sensitivity")
    shifted = venue.bars.copy()
    lo, hi = venue.index(first), venue.index(end)
    timestamps = np.arange(first, end, DAY)+FILL_DELAY+hours*3600
    with np.load(source/"hours.npz", allow_pickle=False) as markets:
        for j, s in enumerate(venue.symbols):
            rows = markets[s]
            subset = rows[rows[:, 0].searchsorted(timestamps)]
            if not np.array_equal(subset[:, 0], timestamps) or np.any(subset[:, 5] <= 0):
                raise ValueError("Missing later fills")
            shifted[MORNING, lo:hi, j] = subset[:, 1]
    return replace(venue, bars=shifted)


def both(tape: Tape, first: int, end: int, picks: dict, hours: int = 0) -> dict:
    answers = {}
    for case in COSTS:
        item = simulate(tape, first, end, RULES[KEY], picks, CASES[case])
        if hours:
            for t in item["trades"]:
                t["entry"] += hours*3600
                if t["kind"] not in ("mark", "unpriced"):
                    t["exit"] += hours*3600
        item["summary"] = profile(item)
        answers[case] = item
    return answers


def challenge(root: Path) -> dict:
    tape = load_spot(root)
    ids = tuple(tape.symbols.index(k) for k in FLOW)
    sample = take(tape, ids)
    with np.load(root/"challenge.npz", allow_pickle=False) as data:
        raw = dict(data)
    checks = {}
    for period, dates in {"early": ("2018-04-02", "2019-01-07"), **PERIODS}.items():
        first, end = map(midnight, dates)
        pools = [ids]
        if period in ("validation", "test"):
            pools.extend((ids[0], *j) for j in siblings(tape, first))
        checks[period] = []
        for pool in pools:
            local = take(tape, pool)
            signals, control, coverage = btc_orders(local, btc_flows(local, raw), first, end)
            checks[period].append({
                "assets": list(local.symbols), "daily_available": coverage, "first": first, "end": end,
                "original": both(local, first, end, signals), "control": both(local, first, end, control),
            })
    first, end = map(midnight, PERIODS["test"])
    picks, _, _ = btc_orders(sample, btc_flows(sample, raw), first, end)
    removals = {}
    for j, name in enumerate(sample.symbols):
        if name == "BTCUSDT":
            continue
        subset = {i: Decision(tuple(v for v in x.buy if v != j), tuple(v for v in x.keep if v != j))
                  for i, x in picks.items()}
        removals[name] = {c: v["summary"] for c, v in both(sample, first, end, subset).items()}
    market = {}
    for name in ("okx", "bybit"):
        venue = alternate(sample, first, end, root/name)
        market[name] = {"0": both(venue, first, end, picks)}
        for hours in (1, 3, 6, 12):
            later = later_fill(venue, first, end, root/name, hours)
            market[name][str(hours)] = both(later, first, end, picks, hours)
    first, end = map(midnight, ("2026-12-14", "2026-12-18"))
    fresh = extended_tape(root, sample)
    last, _, _ = btc_orders(fresh, btc_flows(fresh, raw), first, end)
    extension = {case: simulate(fresh, first, end, RULES[KEY], last, CASES[case], allow_partial=True)
                 for case in COSTS}
    return {"periods": checks, "without_one": removals, "markets": market, "extension": extension}

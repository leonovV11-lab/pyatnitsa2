"""Research-only three-day recoveries during weak BTC periods. No live execution."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from research_spot_challenge import btc_flows, btc_orders
from research_spot_portfolio import BUY_QUOTE, QUOTE, Decision, Tape, midnight
from research_spot_replication import take
from research_spot_signals import HISTORY, Screen, ranked
from research_spot_sources import FLOW, load_spot, verify_files
from research_spot_study import PERIODS
from research_spot_transfer import (
    BOOK_RULE,
    Schedule,
    _screen,
    checked_archive,
    replay_schedules,
)

VARIANTS = ("resilient", "deep", "bounce", "btc_bounce")
FLAT = Decision((), ())


def broad_shock(frame: Screen) -> bool:
    returns = frame.r1[frame.large]
    return bool(len(returns) >= 20 and (returns < 0).sum()*4 >= 3*len(returns)
                and np.median(returns) <= -.03 and not frame.up)


def choices(frame: Screen, previous: Screen | None) -> dict[str, tuple[int, ...]]:
    """Compare weak and resilient names on the same shock. A rebound needs one further close."""
    result: dict[str, tuple[int, ...]] = {}
    if broad_shock(frame):
        falling = frame.large & (frame.r1 < 0) & (frame.ids != frame.btc)
        sigma = np.maximum(np.std(frame.returns[-29:-1], axis=0), .01)
        severity = frame.r1 / sigma
        result["resilient"] = ranked(frame.ids, severity, falling, 2)
        result["deep"] = ranked(frame.ids, -severity, falling, 2)
        if frame.liquid[frame.btc]:
            result["btc_bounce"] = (frame.btc,)
    if (previous is not None and broad_shock(previous) and frame.r1[frame.btc] > 0
            and not frame.up):
        share = frame.bars[BUY_QUOTE, -2:]/frame.bars[QUOTE, -2:]
        delta = share[1]-share[0]
        valid = (previous.large & (previous.r1 < 0) & (frame.ids != frame.btc)
                 & frame.liquid & (delta > 0) & (frame.r1 > 0))
        result["bounce"] = ranked(frame.ids, delta, valid, 2)
    return result


def schedules(tape: Tape, first: int, stop: int, trend: dict[int, Decision]) -> Schedule:
    if not HISTORY < first < stop <= tape.bars.shape[1]:
        raise ValueError("Need a completed pre-shock window")
    out: Schedule = {k: {} for key in VARIANTS for k in (key, "mixed_"+key)}
    holds: dict[str, tuple[int, tuple[int, ...]]] = {}
    previous = _screen(tape, first-1)
    for day in range(first, stop):
        frame = _screen(tape, day)
        options = choices(frame, previous)
        switch = previous.up != frame.up
        if switch:
            holds.clear()
        for key in VARIANTS:
            end, symbols = holds.get(key, (0, ()))
            if day < end:
                weak = Decision((), symbols)
            elif selected := options.get(key):
                holds[key] = day+3, selected
                weak = Decision(selected, ())
            else:
                weak = FLAT
            out[key][day] = weak
            if frame.up:
                pick = trend.get(day, FLAT)
                mixed = Decision(pick.buy, ()) if switch else pick
            else:
                mixed = weak
            out["mixed_"+key][day] = mixed
        previous = frame
    return out


def run(root: Path) -> dict:
    verify_files(root, json.loads((root/"edge-plan.json").read_bytes())["data"])
    tape = load_spot(root)
    archive = json.loads((root/"transfer-inputs.json").read_bytes())
    raw = checked_archive(root, "challenge.npz", archive)
    ids = tuple(tape.symbols.index(k) for k in FLOW)
    pool = take(tape, ids)
    quotes = btc_flows(pool, raw)
    output = {}
    for period, dates in PERIODS.items():
        start, end = map(midnight, dates)
        original, _, _ = btc_orders(pool, quotes, start, end)
        trend = {day: Decision(tuple(ids[i] for i in row.buy), tuple(ids[i] for i in row.keep))
                 for day, row in original.items()}
        schedule = schedules(tape, tape.index(start), tape.index(end), trend)
        schedule["trend_check"] = trend
        results = replay_schedules(tape, start, end, schedule, BOOK_RULE)
        output[period] = {"first": start, "end": end, "models": results}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    json.dump(run(parser.parse_args().folder), sys.stdout, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()

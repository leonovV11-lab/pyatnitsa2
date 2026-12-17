"""Compare Monday screening with three non-overlapping two-day entry windows."""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from research_pullback import Hour
from research_weekly import BAR, LOOKBACK, WEEK, Leader, load_panel, simulate
from research_weekly_retest import CASES, WAIT_BARS, confirm, describe, shortlist

ROUNDS = (0, WAIT_BARS, 2 * WAIT_BARS)


def allocate(rounds: Sequence[Sequence[Leader]]) -> list[Leader]:
    """Reserve each of five weekly slots once. Never reuse cash from a future sale."""
    if not 1 <= len(rounds) <= len(ROUNDS):
        raise ValueError("Invalid round count")
    accepted: dict[str, Leader] = {}
    for offset, signals in zip(ROUNDS[:len(rounds)], rounds, strict=True):
        for order in sorted(signals, key=lambda x: (x.signal_bar, x.symbol)):
            if not 2 <= order.signal_bar <= WAIT_BARS:
                raise ValueError("Confirmation outside the screening period")
            accepted.setdefault(order.symbol, replace(order, signal_bar=offset + order.signal_bar))
            if len(accepted) == 5:
                return list(accepted.values())
    return list(accepted.values())


def screen(panel: Mapping[str, Sequence[Hour]], index: int, monday: int) -> dict[str, list[Leader]]:
    """Ranking uses only the 28 days ending at each screening, with fixed order deadlines."""
    batches: dict[str, list[list[Leader]]] = {"relative": [], "rebound": []}
    for offset in ROUNDS:
        i = index + offset
        now = monday + offset * BAR
        history = {s: rows[i-LOOKBACK:i] for s, rows in panel.items()}
        watch = shortlist(history, decision=now)
        following = {s: rows[i:i+WAIT_BARS] for s, rows in panel.items()}
        for label, signals in batches.items():
            batch = confirm(watch[label], following, decision=now)
            signals.append(batch)
    return {f"{label}_{n}": allocate(signals[:n]) for label, signals in batches.items() for n in (1, 3)}


def rescan(folder: Path, venue: str) -> dict:
    meta, rules, panel = load_panel(folder, venue)
    models: dict[str, list[dict]] = {}
    for now in range(meta["evaluation"], meta["end"], WEEK):
        i = (now - meta["start"]) // BAR
        orders = screen(panel, i, now)
        tape = {s: rows[i:i+42] for s, rows in panel.items()}
        for name, signals in orders.items():
            for case in CASES:
                result = simulate(signals, tape, rules, decision=now, venue=venue, confirmed_trail=True,
                                  stress=case == "stress", extra_cost=case == "cost", extra_delay=case == "delay")
                models.setdefault(f"{name}_{case}", []).append(result)
    return {k: {"windows": v, "summary": describe(v)} for k, v in models.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--venue", choices=("okx", "binance"), default="okx")
    args = parser.parse_args()
    json.dump(rescan(args.folder, args.venue), sys.stdout, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()

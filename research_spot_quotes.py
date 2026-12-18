"""Cross-quote confirmation and a separate four-day extension. All executions use USDT."""
import json
from pathlib import Path

import numpy as np

from research_spot_portfolio import (
    BUY_QUOTE,
    CASES,
    DAY,
    FILL_DELAY,
    QUOTE,
    Decision,
    Tape,
    midnight,
    simulate,
)
from research_spot_replication import profile, take
from research_spot_signals import HISTORY, RULES, Screen, members, ranked
from research_spot_sources import FLOW, load_spot, verify_files
from research_spot_study import PERIODS

QUOTES = ("USDC", "FDUSD", "EUR", "BTC")


def change(values: np.ndarray) -> np.ndarray:
    """Use only the last 31 fully observed days passed by the caller."""
    if values.shape[0] != 31 or values.shape[-1] != 2:
        raise ValueError("Invalid change window")
    q, buys = values[..., 0], values[..., 1]
    return (buys[-3:].sum(axis=0)/q[-3:].sum(axis=0)
            - buys[:-3].sum(axis=0)/q[:-3].sum(axis=0))


def align(root: Path, tape: Tape) -> np.ndarray:
    result = np.full((len(QUOTES), tape.bars.shape[1], len(tape.symbols), 2), np.nan)
    with np.load(root/"quotes.npz", allow_pickle=False) as data:
        for i, quote in enumerate(QUOTES):
            for j, s in enumerate(tape.symbols):
                asset = s[:-4]
                if asset == quote:
                    continue
                rows = data[asset+quote]
                times = rows[:, 0]
                if (rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all()
                        or np.any((times-tape.start) % DAY) or np.any(np.diff(times) <= 0)
                        or np.any(rows[:, 1] <= 0) or np.any(rows[:, 2] < 0) or np.any(rows[:, 2] > rows[:, 1])):
                    raise ValueError("Invalid alternate quotes")
                indices = (times.astype(int)-tape.start)//DAY
                if np.any(indices < 0) or np.any(indices >= result.shape[1]):
                    raise ValueError("Quote dates outside test")
                result[i, indices, j] = rows[:, 1:]
    return result


def signals(tape: Tape, first: int, end: int, extra: np.ndarray | None = None) -> tuple[dict, dict]:
    """Market controls differ only in which assets have usable observations."""
    i0, i1 = tape.index(first), tape.index(end)
    btc = tape.symbols.index("BTCUSDT")
    schedules: dict[str, dict[int, Decision]] = {}
    counts: dict[str, int] = {}
    for i in range(i0, i1):
        block = tape.bars[:, i-HISTORY:i]
        screen = Screen(block, np.full(len(tape.symbols), HISTORY), btc)
        original = change(np.stack([block[QUOTE, -31:], block[BUY_QUOTE, -31:]], axis=-1))
        active = screen.liquid & (screen.r1 > 0) & (screen.last > screen.ma28)
        held = members(screen.ids, screen.liquid & (screen.last > screen.low20))
        scores = {"USDT": original}
        if extra is not None:
            matrices = extra[:, i-31:i]
            shifts = []
            for name, window in zip(QUOTES, matrices, strict=True):
                floor = 1 if name == "BTC" else 100_000
                traded = (np.median(window[-28:, :, 0], axis=0) >= floor) & (window[-1, :, 0] >= floor/4)
                signal = np.where(traded, change(window), np.nan)
                shifts.append(signal)
                scores[name] = signal
                scores[name+"_control"] = np.where(np.isfinite(signal), original, np.nan)
            other = np.stack(shifts)
            available = np.isfinite(other).sum(axis=0)
            consensus = (original+np.nansum(other, axis=0))/(available+1)
            agree = ((original > 0) & np.any(other > 0, axis=0))
            scores["consensus"] = np.where(available > 0, np.where(agree, consensus, 0.), np.nan)
            scores["consensus_control"] = np.where(available > 0, original, np.nan)
        for k, score in scores.items():
            counts[k] = counts.get(k, 0) + int(np.isfinite(score).sum())
            picks = Decision(ranked(screen.ids, score, active & (score > 0)), held)
            schedules.setdefault(k, {})[i] = picks
            schedules.setdefault(k+"_gate", {})[i] = picks if screen.up else Decision((), ())
    return schedules, counts


def extended_tape(root: Path, tape: Tape) -> Tape:
    start, stop = map(midnight, ("2026-12-14", "2026-12-18"))
    if tape.index(start) != tape.bars.shape[1]:
        raise ValueError("Extension must begin after the last complete week")
    block = np.full((8, 4, len(tape.symbols)), np.nan)
    with np.load(root/"tail.npz", allow_pickle=False) as file:
        times = np.arange(start, stop, DAY)
        for j, s in enumerate(tape.symbols):
            d, m = file[s+"_0"], file[s+"_"+str(FILL_DELAY)]
            if (not np.array_equal(d[:, 0], times) or not np.array_equal(m[:, 0], times+FILL_DELAY)
                    or not np.isfinite(d).all() or not np.isfinite(m).all()
                    or np.any(d[:, 1:8] <= 0) or np.any(m[:, 1:8] <= 0)
                    or np.any(d[:, 8] > d[:, 6]) or np.any(d[:, 8] < 0)):
                raise ValueError("Incomplete new days")
            block[:7, :, j] = d[:, [1, 2, 3, 4, 5, 6, 8]].T
            block[7, :, j] = m[:, 1]
    return Tape(tape.start, tape.symbols, tape.terms, np.concatenate((tape.bars, block), axis=1))


def tail(root: Path, tape: Tape) -> dict:
    start, stop = map(midnight, ("2026-12-14", "2026-12-18"))
    extended = extended_tape(root, tape)
    schedules, _ = signals(extended, start, stop)
    return {name: {c: simulate(extended, start, stop, RULES["same_clock_scale"],
                               s, CASES[c], allow_partial=True) for c in ("base", "stress")}
            for name, s in schedules.items()}


def quote_checks(root: Path) -> dict:
    verify_files(root, json.loads((root/"edge-plan.json").read_bytes())["data"])
    tape = load_spot(root)
    core = take(tape, tuple(tape.symbols.index(s) for s in FLOW))
    alternate = align(root, core)
    result = {}
    for period in ("validation", "test"):
        start, end = map(midnight, PERIODS[period])
        schedules, count = signals(core, start, end, alternate)
        models = {}
        for name, s in schedules.items():
            models[name] = {}
            for case in ("base", "stress"):
                ledger = simulate(core, start, end, RULES["same_clock_scale"], s, CASES[case])
                ledger["summary"] = profile(ledger)
                models[name][case] = ledger
        result[period] = {"first": start, "end": end, "models": models, "available_days_by_symbol": count}
    result["extension"] = tail(root, core)
    return result

"""One-off spot research with unseen quote flows and past-only five-day learning."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from research_spot_challenge import btc_flows, btc_orders
from research_spot_forward import weekly_review
from research_spot_portfolio import (
    BUY_QUOTE,
    CASES,
    CLOSE,
    DAY,
    HIGH,
    LOW,
    MORNING,
    QUOTE,
    Decision,
    Rule,
    Tape,
    midnight,
    simulate,
)
from research_spot_quotes import change
from research_spot_replication import take
from research_spot_signals import HISTORY, Screen, members, ranked, spread_risk
from research_spot_sources import FLOW, load_spot, verify_files
from research_spot_study import PERIODS

CURRENCIES = ("ETH", "BNB")
BOOK_RULE = Rule(2, 14, 2, sizing="scale")
WEEK_RULE = Rule(3, 5, sizing="scale")
EXAMPLES = 104
MIN_EXAMPLES = 26
WINDOW = 5
NAMES = ("price_week", "relative_week", "relative_gate", "relative_agree")
Schedule = dict[str, dict[int, Decision]]
Example = tuple[np.ndarray, np.ndarray]


def other_quotes(tape: Tape, raw: dict[str, np.ndarray], name: str) -> np.ndarray:
    """Map quote turnover and aggressive buy turnover. Gaps never become zero volume."""
    if name not in CURRENCIES:
        raise ValueError("Unsupported quote")
    aligned = np.full((*tape.bars.shape[1:], 2), np.nan)
    for j, symbol in enumerate(tape.symbols):
        key = symbol.removesuffix("USDT")+name
        if key not in raw:
            continue
        x = raw[key]
        if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all()
                or np.any((x[:, 0]-tape.start) % DAY) or np.any(np.diff(x[:, 0]) <= 0)
                or np.any(x[:, 1] <= 0) or np.any(x[:, 2] < 0) or np.any(x[:, 2] > x[:, 1])):
            raise ValueError(f"{key}: bad quote history")
        idx = ((x[:, 0]-tape.start)//DAY).astype(int)
        if np.any((idx < 0) | (idx >= len(aligned))):
            raise ValueError("Price and volume years disagree")
        aligned[idx, j] = x[:, 1:]
    return aligned


def _screen(tape: Tape, day: int) -> Screen:
    if day < HISTORY or day > tape.bars.shape[1]:
        raise ValueError("Not enough completed days")
    return Screen(tape.bars[:, day-HISTORY:day], np.full(len(tape.symbols), HISTORY),
                  tape.symbols.index("BTCUSDT"))


def cross_signals(tape: Tape, raw: dict[str, np.ndarray], first: int, stop: int) -> tuple[Schedule, dict]:
    """Identical ex-ante pools for each secondary currency and its USDT comparator."""
    if not HISTORY <= first < stop <= tape.bars.shape[1]:
        raise ValueError("Need warmup before measurement")
    currencies = {name: other_quotes(tape, raw, name) for name in CURRENCIES}
    schedules: Schedule = {}
    counts: dict[str, int] = {k: 0 for k in CURRENCIES}
    symbols: dict[str, set[int]] = {k: set() for k in CURRENCIES}
    for day in range(first, stop):
        frame = _screen(tape, day)
        local = frame.bars[:, -31:]
        usdt = change(np.stack([local[QUOTE], local[BUY_QUOTE]], axis=-1))
        active = frame.liquid & (frame.r1 > 0) & (frame.last > frame.ma28)
        held = members(frame.ids, frame.liquid & (frame.last > frame.low20))
        changes = []
        masks = []
        scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, book in currencies.items():
            window = book[day-31:day]
            dollar = local[CLOSE, :, tape.symbols.index(name+"USDT")]
            turnover = window[:, :, 0]*dollar[:, None]
            delta = change(window)
            eligible = (np.isfinite(delta) & (np.median(turnover[-28:], axis=0) >= 100_000)
                        & (turnover[-1] >= 25_000))
            counts[name] += int(np.sum(eligible & frame.liquid))
            symbols[name].update(members(frame.ids, eligible & frame.liquid))
            changes.append(delta)
            masks.append(eligible)
            scores[name+"_shift"] = delta, eligible
            scores[name+"_control"] = usdt, eligible
        valid = masks[0] | masks[1]
        average = (np.where(masks[0], changes[0], 0) + np.where(masks[1], changes[1], 0))
        average /= np.maximum(1, np.sum(masks, axis=0))
        scores["book_mean"] = average, valid
        scores["book_control"] = usdt, valid
        scores["book_liquid"] = average, valid & frame.large
        scores["book_agree"] = average, valid & (usdt > 0)
        scores["book_free"] = average, valid
        for key, (strength, mask) in scores.items():
            target = schedules.setdefault(key, {})
            if frame.up or key == "book_free":
                target[day] = Decision(ranked(frame.ids, strength, active & mask & (strength > 0)), held)
            else:
                target[day] = Decision((), ())
    coverage = {k: {"asset_days": counts[k], "assets": len(symbols[k])} for k in counts}
    return schedules, coverage


def features(frame: Screen) -> tuple[np.ndarray, np.ndarray]:
    """Robust cross-sectional locations. No future membership or full-history scaling."""
    ids = np.flatnonzero(frame.large)
    if len(ids) == 0:
        return ids, np.empty((0, 12))
    q = frame.bars[QUOTE][:, ids]
    flow = frame.bars[BUY_QUOTE][:, ids]
    r = frame.returns[:, ids]
    btc = frame.returns[:, frame.btc]
    recent = r[-28:]
    base = btc[-28:]
    centered = base - np.mean(base)
    beta = centered @ recent / max(float(centered@centered), 1e-8)
    residual = recent - base[:, None]*beta
    high = frame.bars[HIGH, -7:, ids].max(axis=1)
    low = frame.bars[LOW, -7:, ids].min(axis=1)
    trend = r.sum(axis=0)
    vol = np.std(recent, axis=0)
    shift = change(np.stack((q[-31:], flow[-31:]), axis=-1))
    value = np.column_stack((
        trend, recent.sum(axis=0), recent[-7:].sum(axis=0), recent[-1], vol, frame.downside[ids],
        residual[-7:].sum(axis=0), shift, np.log(q[-3:].mean(axis=0) / q[-31:-3].mean(axis=0)),
        (frame.last[ids]-low) / np.maximum(high-low, 1e-10), beta, np.log(q[-28:].sum(axis=0)),
    ))
    if not np.all(np.isfinite(value)):
        raise ValueError("Invalid training input")
    centered = value-np.median(value, axis=0)
    return ids, np.clip(centered/np.maximum(np.std(value, axis=0), 1e-8), -3, 3)


def train_example(tape: Tape, ids: np.ndarray, x: np.ndarray, day: int, as_of: int) -> Example | None:
    """Labels only available *after* Saturday 09:00 MSK. Missing exits take the downside cap."""
    if not 0 <= day < day+WINDOW < as_of <= tape.bars.shape[1] or len(x) != len(ids):
        raise ValueError("Leaking or inconsistent training interval")
    opening = tape.bars[MORNING, day, ids]
    closing = tape.bars[MORNING, day+WINDOW, ids]
    filled = np.isfinite(opening) & (opening > 0)
    if np.sum(filled) < 3:
        return None
    path = tape.bars[CLOSE, day:day+WINDOW][:, ids]
    valid = np.isfinite(closing) & (closing > 0) & np.all(np.isfinite(path) & (path > 0), axis=0)
    gross = np.where(valid, closing, 0)[filled]/opening[filled]-1
    # Symmetric cap is only for fitting. Portfolio losses, delistings and fees are never clipped.
    y = np.clip(gross, -.35, .35)
    return x[filled], y-y.mean()


def _fit(samples: list[Example], x: np.ndarray) -> np.ndarray:
    """Equal total weight per training Monday, irrespective of how many coins were liquid."""
    gram = np.eye(x.shape[1]) * (len(samples)*.25)
    rhs = np.zeros(x.shape[1])
    for matrix, label in samples:
        gram += (matrix.T@matrix)/len(label)
        rhs += (matrix.T@label)/len(label)
    return np.round(x @ np.linalg.solve(gram, rhs), 10)


def rolling_signals(tape: Tape, first: int, stop: int) -> tuple[Schedule, list[dict]]:
    """One irreversible time direction. The current Monday never contributes a training label."""
    if (not HISTORY <= first < stop <= tape.bars.shape[1] or (stop-first) % 7
            or ((tape.start+10800)//DAY+first-4) % 7):
        raise ValueError("Require completed Moscow weeks")
    schedules: Schedule = {name: {} for name in NAMES}
    info = []
    earliest = first-min(EXAMPLES, (first-HISTORY)//7)*7
    samples: list[tuple[int, Example]] = []
    previous = None
    for day in range(earliest, stop, 7):
        if previous is not None:
            when, indices, matrix = previous
            row = train_example(tape, indices, matrix, when, day)
            if row is not None:
                samples.append((when, row))
        frame = _screen(tape, day)
        ids, x = features(frame)
        previous = day, ids, x
        if day < first:
            continue
        samples = [(d, row) for d, row in samples if d >= day-7*EXAMPLES]
        history = [pair for _, pair in samples]
        info.append({"day": day, "symbols": len(ids), "training_weeks": len(history),
                     "last_maturity": samples[-1][0]+WINDOW if samples else None})
        if len(history) < MIN_EXAMPLES or len(ids) < 3:
            continue
        splits = len(history)//2
        forecast = _fit(history, x)
        agreement = np.minimum(_fit(history[:splits], x), _fit(history[splits:], x))
        hurdle = .014  # only compare expected relative performance, not a guarantee of net return
        above = frame.last[ids] > frame.ma28[ids]
        estimates = {
            "price_week": (frame.r28[ids], above & (frame.r28[ids] > 0)),
            "relative_week": (forecast, forecast > hurdle),
            "relative_gate": (forecast, frame.up & above & (forecast > hurdle)),
            "relative_agree": (agreement, frame.up & above & (agreement > hurdle)),
        }
        for name, (values, eligible) in estimates.items():
            ordered = ranked(ids, values, eligible, 12)
            diverse = spread_risk(ordered, frame.returns[-56:])
            schedules[name][day] = Decision(diverse[:3], ())
    return schedules, info


def replay_schedules(tape: Tape, start: int, end: int, orders: Schedule, rule: Rule) -> dict:
    answers = {}
    for model, instructions in orders.items():
        answers[model] = {}
        for case in ("base", "stress", "raw", "cost", "delay"):
            ledger = simulate(tape, start, end, rule, instructions, CASES[case])
            ledger["summary"] = weekly_review(ledger)
            answers[model][case] = ledger
    return answers


def reference(tape: Tape, raw: dict, start: int, end: int) -> dict:
    """Same BTC rule across cost-only, lag-only and joint stresses, with and without NEAR."""
    pool = take(tape, tuple(tape.symbols.index(k) for k in FLOW))
    picks, _, _ = btc_orders(pool, btc_flows(pool, raw), start, end)
    drop = pool.symbols.index("NEARUSDT")
    without = {i: Decision(tuple(a for a in row.buy if a != drop), tuple(a for a in row.keep if a != drop))
               for i, row in picks.items()}
    return replay_schedules(pool, start, end, {"BTC_gate": picks, "BTC_ex_near": without}, BOOK_RULE)


def checked_archive(root: Path, name: str, expected: dict) -> dict[str, np.ndarray]:
    if name not in ("other-books.npz", "challenge.npz"):
        raise ValueError("Unexpected quote archive")
    with (root/name).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected[name]:
            raise ValueError("Changed quote archive")
        f.seek(0)
        with np.load(f, allow_pickle=False) as data:
            return dict(data)


def run(root: Path, *, price_only: bool = False) -> dict:
    plan = json.loads((root/"edge-plan.json").read_bytes())
    verify_files(root, plan["data"])
    tape = load_spot(root)
    raw = {}
    btc = {}
    if not price_only:
        archive = json.loads((root/"transfer-inputs.json").read_bytes())
        raw = checked_archive(root, "other-books.npz", archive)
        btc = checked_archive(root, "challenge.npz", archive)
        for quote in CURRENCIES:
            if not any(k.endswith(quote) and len(v) for k, v in raw.items()):
                raise ValueError("Missing quote cohort")
    output = {}
    for name, dates in PERIODS.items():
        start, end = map(midnight, dates)
        a, b = tape.index(start), tape.index(end)
        weekly, training = rolling_signals(tape, a, b)
        results = replay_schedules(tape, start, end, weekly, WEEK_RULE)
        coverage = {}
        if raw:
            books, coverage = cross_signals(tape, raw, a, b)
            results.update(replay_schedules(tape, start, end, books, BOOK_RULE))
            results.update(reference(tape, btc, start, end))
        output[name] = {"first": start, "end": end, "models": results, "training": training,
                        "coverage": coverage}
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--price-only", action="store_true", help="Run weekly models without extra quote markets")
    args = parser.parse_args()
    json.dump(run(args.folder, price_only=args.price_only), sys.stdout, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()

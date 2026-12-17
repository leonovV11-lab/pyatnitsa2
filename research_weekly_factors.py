"""Offline point-in-time factor ranking for the weekly spot portfolio.

All time arguments are UTC seconds. A candle timestamp is its inclusive open.
Perpetual closes use exclusive ends. Funding times are rounded up to seconds.
"""
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from statistics import fmean

import numpy as np

from market import InstrumentRules
from research_pullback import BTC, Hour
from research_weekly import BAR, EXCLUDED, LOOKBACK, WEEK, Leader, _validate, simulate
from research_weekly_retest import confirm, shortlist

ETH = "ETH/USDT"
DAY = 86400
GROUPS = {
    "price": ("relative_7d", "atr_change", "vwap_gap", "btc_beta"),
    "flow": ("turnover_jump", "buy_imbalance"),
    "market": ("btc_downside", "eth_btc"),
    "derivatives": ("funding", "basis"),
    "fed": ("rate_change",),
}
NAMES = tuple(n for group in GROUPS.values() for n in group)
VARIANTS = {"full": tuple(GROUPS), "price_only": ("price",)}
for omitted in GROUPS:
    VARIANTS["no_" + omitted] = tuple(g for g in GROUPS if g != omitted)


@dataclass(frozen=True)
class Context:
    decision: int
    funding: float
    basis: float
    rate_change: float


@dataclass(frozen=True)
class Candidate:
    idea: Leader
    features: tuple[float, ...]


@dataclass(frozen=True)
class Outcome:
    decision: int
    candidate: Candidate
    contribution: float  # percentage points of total principal, zero if never filled


def context(decision: int, spot: Mapping[str, Sequence[Hour]],
            derivatives: Mapping[str, dict], events: Sequence[dict]) -> Context:
    """Use settled rates with a one-hour buffer and the latest public rate decision."""
    funding, basis = [], []
    for symbol in (BTC, ETH):
        _validate(spot[symbol], decision - LOOKBACK * BAR, LOOKBACK)
        instrument = derivatives[symbol.replace("/", "")]
        rates = [(t, r) for t, r in instrument["funding"] if decision - 3 * DAY <= t <= decision - 3600]
        if (len(rates) != 9 or any(not 0 <= t - (decision - 3 * DAY + i * 28800) <= 1
                                   for i, (t, _) in enumerate(rates))):
            raise ValueError("Missing or duplicate historical funding")
        funding.append(fmean(r for _, r in rates))
        prices = [v for t, v in instrument["close"] if t == decision]
        if len(prices) != 1 or not 0 < prices[0] < math.inf:
            raise ValueError("Missing or invalid perpetual close")
        basis.append(prices[0] / spot[symbol][-1].close - 1)
    known = [row for row in events if row["time"] <= decision - 3600]
    if not known:
        raise ValueError("No previous rate announcement")
    if len({row["time"] for row in known}) != len(known):
        raise ValueError("Duplicate announcement time")
    last = max(known, key=lambda row: row["time"])
    age = decision - last["time"]
    if age > 70 * DAY or last["change_bps"] is None:
        raise ValueError("Incomplete rate history")
    # Observed change, never interpreted as an unexpected policy move.
    effect = last["change_bps"] * max(0.0, 1 - age / (28 * DAY))
    values = (fmean(funding), fmean(basis), effect)
    if not all(map(math.isfinite, values)):
        raise ValueError("Invalid macro or futures data")
    return Context(decision, *values)


def _atr(bars: Sequence[Hour]) -> float:
    return fmean(max(b.high, p.close) - min(b.low, p.close) for p, b in pairwise(bars))


def candidates(history: Mapping[str, Sequence[Hour]], flow: Mapping[str, Sequence[Sequence[float]]],
               benchmarks: Mapping[str, Sequence[Hour]], common: Context) -> list[Candidate]:
    """Build the liquid universe before any selection, confirmation or execution."""
    now = common.decision
    if now % DAY or datetime.fromtimestamp(now, UTC).weekday() != 0:
        raise ValueError("Expected Monday UTC")
    liquid: dict[str, float] = {}
    for symbol, bars in history.items():
        _validate(bars, now - LOOKBACK * BAR, LOOKBACK)
        if symbol.endswith("/USDT") and symbol.split("/")[0] not in EXCLUDED:
            volume = sum(b.turnover for b in bars[-42:])
            if volume >= 14_000_000 and all(b.turnover > 0 for b in bars[-42:]):
                liquid[symbol] = volume
    if BTC not in liquid or len(liquid) < 10:
        return []
    for name in (BTC, ETH):
        _validate(benchmarks[name], now - LOOKBACK * BAR, LOOKBACK)
    btc, eth = benchmarks[BTC], benchmarks[ETH]
    reference = btc[-1].close / btc[-43].close
    downside = min(0.0, btc[-1].close / btc[-7].close - 1)
    ratio = (eth[-1].close / eth[-43].close) / reference - 1
    btc_moves = [math.log(b.close / p.close) for p, b in pairwise(btc)]
    mean_move = fmean(btc_moves)
    centered = [v - mean_move for v in btc_moves]
    variation = math.fsum(x*x for x in centered)
    pool = []
    for symbol in sorted(liquid, key=lambda s: (-liquid[s], s))[:40]:
        if symbol == BTC:
            continue
        bars = history[symbol]
        price = bars[-1].close
        atr = _atr(bars[-43:])
        prior = _atr(bars[-85:-42])
        base = sum(b.base_volume for b in bars[-42:])
        if min(atr, prior, base) <= 0:
            continue
        tape = flow[symbol]
        if len(tape) != 6 or any(t != now + (i-6)*BAR or not 0 <= buy <= q < math.inf
                                 for i, (t, q, buy) in enumerate(tape)):
            raise ValueError("Expected aligned Binance spot turnover and taker buys")
        quote = sum(row[1] for row in tape)
        if quote <= 0:
            raise ValueError("No Binance trade flow")
        imbalance = 2 * sum(row[2] for row in tape) / quote - 1
        jump = 6 * sum(b.turnover for b in bars[-6:]) / sum(b.turnover for b in bars[-42:-6])
        moves = (math.log(b.close / p.close) for p, b in pairwise(bars))
        beta = math.fsum(x*y for x, y in zip(centered, moves, strict=True)) / variation if variation else 0
        beta = min(3.0, max(-1.0, beta))
        features = (price / bars[-43].close - reference, math.log(atr / prior),
                    price * base / liquid[symbol] - 1, beta, math.log(jump), imbalance,
                    downside * beta, ratio * beta, common.funding * beta,
                    common.basis * beta, common.rate_change * beta)
        if not all(map(math.isfinite, features)):
            raise ValueError("Invalid factor inputs")
        pool.append(Candidate(Leader(symbol, 0, price, min(0.12, max(0.06, 3 * atr / price))), features))
    return pool


def _fit(x: np.ndarray, y: np.ndarray, weights: np.ndarray, penalty: float) -> tuple[np.ndarray, float]:
    mx = np.average(x, axis=0, weights=weights)
    my = float(np.average(y, weights=weights))
    matrix = x - mx
    left = matrix.T * weights
    coef = np.linalg.solve(left @ matrix + penalty*np.eye(x.shape[1]), left @ (y - my))
    return coef, float(my - mx @ coef)


def forecasts(past: Sequence[Outcome], pool: Sequence[Candidate], *, decision: int) -> dict[str, dict[str, float]]:
    """One unit of training weight per completed week. No future rows, even for scaling."""
    if any(row.decision + WEEK > decision or (decision - row.decision) % WEEK for row in past):
        raise ValueError("Unfinished or misaligned training week")
    identity = [(r.decision, r.candidate.idea.symbol) for r in past]
    if len(set(identity)) != len(identity) or len({c.idea.symbol for c in pool}) != len(pool):
        raise ValueError("Duplicate candidate")
    empty: dict[str, dict[str, float]] = {k: {} for k in VARIANTS}
    if not pool or not past:
        return empty
    dates, counts = np.unique([key[0] for key in identity], return_inverse=False, return_counts=True)
    if len(dates) < 52:
        return empty
    mass = dict(zip(dates, 1.0 / counts, strict=True))
    weights = np.array([mass[t] for t, _ in identity])
    symbols = np.array([sym for _, sym in identity])
    train = np.array([r.candidate.features for r in past], dtype=float)
    y = np.array([r.contribution for r in past], dtype=float)
    test = np.array([c.features for c in pool], dtype=float)
    if not all(np.isfinite(a).all() for a in (train, y, test)):
        raise ValueError("Non-finite training data")
    mean = np.average(train, weights=weights, axis=0)
    std = np.sqrt(np.average((train - mean)**2, weights=weights, axis=0))
    scale = np.where(std > 1e-10, std, 1.0)
    # A group of correlated columns cannot multiply its vote by sheer count.
    divisor = np.array([math.sqrt(len(group)) for group in GROUPS.values() for _ in group])
    x = np.clip((train - mean) / scale, -3, 3) / divisor
    z = np.clip((test - mean) / scale, -3, 3) / divisor
    rows = [np.flatnonzero(symbols == c.idea.symbol) for c in pool]
    results = {}
    for model, groups in VARIANTS.items():
        columns = [NAMES.index(key) for g in groups for key in GROUPS[g]]
        xm, zm = x[:, columns], z[:, columns]
        coef, intercept = _fit(xm, y, weights, 16)
        predicted = zm @ coef + intercept
        residuals = y - (xm @ coef + intercept)
        # Partial pooling. A never-seen asset uses only the general model.
        for i, idx in enumerate(rows):
            if len(idx) >= 26:
                slope, offset = _fit(xm[idx], residuals[idx], np.ones(len(idx)), 104)
                predicted[i] += len(idx) / (len(idx)+104) * (zm[i] @ slope + offset)
        results[model] = {c.idea.symbol: float(v) for c, v in zip(pool, predicted, strict=True)}
    return results


def choose(pool: Sequence[Candidate], scores: Mapping[str, float]) -> list[Leader]:
    """The target never determines the entry count, size, or amount of risk."""
    ranked = sorted((c.idea for c in pool if scores.get(c.idea.symbol, 0) > 0),
                    key=lambda idea: (-scores[idea.symbol], idea.symbol))
    return ranked[:5]


def optimism(history: Sequence[dict], decision: int) -> float | None:
    """Past overestimation per watch, including unfilled and rejected candidates."""
    if len(history) < 26:
        return None
    excess = []
    count = 0
    for i, record in enumerate(history[-26:]):
        if record["start"] + 10800 != decision - (26-i)*WEEK:
            raise ValueError("Unexpected calibration week")
        if record["marks"] or record["thin"]:
            return None
        expected = math.fsum(record["estimates"][s] for s in record["watch"])
        excess.append(expected - record["return_pct"])
        count += len(record["watch"])
    if not all(map(math.isfinite, excess)):
        raise ValueError("Invalid calibration data")
    return max(0.0, math.fsum(excess) / count) if count else None


def evaluate(past: Sequence[Outcome], history: Mapping[str, Sequence[Hour]],
             pool: Sequence[Candidate], tape: Mapping[str, Sequence[Hour]],
             rules: Mapping[str, InstrumentRules], *, decision: int, venue: str,
             score: bool, learn: bool, correction: float | None = None) -> tuple[dict[str, dict], list[Outcome]]:
    """Choose the watch lists before consuming the tape. Train on all eligible ideas."""
    def replay(watch: Sequence[Leader], stress: bool = False) -> dict:
        orders = confirm(watch, tape, decision=decision)
        record = simulate(orders, tape, rules, decision=decision, venue=venue,
                          stress=stress, confirmed_trail=True)
        record["watch"] = [c.symbol for c in watch]
        return record

    results = {}
    if score:
        estimates = forecasts(past, pool, decision=decision)
        lists = {name: choose(pool, pred) for name, pred in estimates.items()}
        if correction is not None and not 0 <= correction < math.inf:
            raise ValueError("Invalid correction")
        adjusted = {} if correction is None else {s: v - correction for s, v in estimates["full"].items()}
        lists["adjusted"] = choose(pool, adjusted)
        lists.update(shortlist(history, decision=decision))
        for name, watch in lists.items():
            results[name] = replay(watch)
        results["full"]["estimates"] = estimates["full"]
        results["adjusted"]["correction"] = correction
        results["adjusted_stress"] = replay(lists["adjusted"], True)
        results["stress"] = replay(lists["full"], True)
    labels = []
    if learn:
        for c in pool:
            result = replay([c.idea])
            if result["marks"] or result["thin"]:
                return results, []  # never train on only the easy fills from a week
            labels.append(Outcome(decision, c, result["return_pct"]))
    return results, labels

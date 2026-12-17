"""Reproduce the two weekly redesigns and their entry/exit controls on local spot data."""

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from statistics import fmean, median

from research_pullback import BTC, Hour
from research_weekly import (
    BAR,
    BUDGET,
    EXCLUDED,
    LOOKBACK,
    TARGET,
    WEEK,
    Leader,
    _validate,
    load_panel,
    select,
    simulate,
    summarize,
)

WAIT_BARS = 12
CASES = ("base", "cost", "delay", "stress")


def shortlist(history: Mapping[str, Sequence[Hour]], *, decision: int) -> dict[str, list[Leader]]:
    """Rank two distinct hypotheses before looking at any candle from this week's tape."""
    relative: list[Leader] = []
    rebound: list[Leader] = []
    low_activity: dict[str, list[Leader]] = {"relative": [], "rebound": []}
    if BTC not in history:
        raise ValueError("Missing BTC history")
    liquid = {}
    for symbol, bars in history.items():
        _validate(bars, decision - LOOKBACK * BAR, LOOKBACK)
        if not symbol.endswith("/USDT") or symbol.split("/")[0] in EXCLUDED:
            continue
        volume = sum(b.turnover for b in bars[-42:])
        if volume >= 14_000_000 and all(b.turnover > 0 for b in bars[-42:]):
            liquid[symbol] = volume
    if BTC not in liquid or len(liquid) < 10:
        return low_activity
    btc = history[BTC]
    benchmark = btc[-1].close / btc[-43].close - 1
    for symbol in sorted(liquid, key=lambda s: (-liquid[s], s))[:40]:
        bars = history[symbol]
        price = bars[-1].close
        change = price / bars[-43].close - 1
        excess = change - benchmark
        pairs = list(pairwise(bars[-43:]))
        atr = fmean(max(b.high, p.close) - min(b.low, p.close) for p, b in pairs)
        if atr <= 0:
            continue
        distance = min(0.12, max(0.06, 3 * atr / price))
        # A strong asset can qualify even during a broad decline.
        if change > 0 and excess >= 0.02 and price <= 1.10 * bars[-7].close:
            noise = math.sqrt(math.fsum(math.log(b.close / p.close) ** 2 for p, b in pairs))
            if noise > 0:
                relative.append(Leader(symbol, excess / noise, price, distance))
        # Seek a discount to the asset's own median, large enough to cover
        # one recent true range and the modeled round trip. Avoid severe crashes.
        anchor = median(b.close for b in bars[-42:])
        if -0.25 <= change < 0 and excess <= -0.03 and anchor - price >= atr + 0.007 * price:
            rebound.append(Leader(symbol, (anchor - price) / atr, price, distance))
    return {k: sorted(v, key=lambda c: (-c.score, c.symbol))[:5]
            for k, v in (("relative", relative), ("rebound", rebound))}


def confirm(watch: Sequence[Leader], tape: Mapping[str, Sequence[Hour]], *, decision: int) -> list[Leader]:
    """Wait for a closed four-hour bar above the prior bar's high. Cancel after two days."""
    orders = []
    for idea in watch:
        bars = tape[idea.symbol][:WAIT_BARS]
        _validate(bars, decision, WAIT_BARS)
        floor = idea.price * (1 - idea.distance)
        for i, (prior, current) in enumerate(pairwise(bars), start=2):
            if min(prior.low, current.low) <= floor:
                break
            if current.close > prior.high and current.close > current.open and min(prior.turnover, current.turnover) > 0:
                orders.append(replace(idea, price=current.close, signal_bar=i, invalidation=floor))
                break
    return sorted(orders, key=lambda c: (c.signal_bar, c.symbol))


def describe(windows: Sequence[dict]) -> dict:
    record = summarize(windows)
    if len(windows) < 2:
        raise ValueError("At least two weeks required")
    values = [w["return_pct"] for w in windows]
    running = peak = max_drop = 0.0
    for value in values:
        running += value
        peak = max(peak, running)
        max_drop = max(max_drop, peak - running)
    record.update(ideas=sum(w["ideas"] for w in windows),
                  stops=sum(t["reason"] == "stop" for w in windows for t in w["trades"]),
                  avg_deployed_pct=100 * fmean(w["deployed"] for w in windows) / float(BUDGET),
                  mean_ex_best=(math.fsum(values) - max(values)) / (len(values) - 1),
                  cumulative_drop_budget_points=max_drop,
                  every_week=all(w["hit"] for w in windows))
    return record


def retest(folder: Path, venue: str) -> dict:
    meta, rules, panel = load_panel(folder, venue)
    start, first, end = (meta[k] for k in ("start", "evaluation", "end"))
    models: dict[str, list[dict]] = {}
    for now in range(first, end, WEEK):
        i = (now - start) // BAR
        past = {s: rows[i-LOOKBACK:i] for s, rows in panel.items()}
        leaders, favorable = select(past, decision=now)
        watch = shortlist(past, decision=now)
        tape = {s: rows[i:i+42] for s, rows in panel.items()}
        for original, revised in (("trend", "relative"), ("leaders", "rebound")):
            old = leaders if original == "leaders" or favorable else []
            new = confirm(watch[revised], tape, decision=now)
            for name, orders, trail in ((original, old, False), (revised, new, True),
                                        (revised + "_entry_only", new, False), (original + "_exit_only", old, True)):
                for case in (CASES if name in {original, revised} else ("base",)):
                    result = simulate(orders, tape, rules, decision=now, venue=venue, confirmed_trail=trail,
                                      stress=case == "stress", extra_cost=case == "cost", extra_delay=case == "delay")
                    result["watch"] = len(watch[revised]) if orders is new else len(old)
                    models.setdefault(f"{name}_{case}", []).append(result)
    return {"target": float(TARGET), "budget": float(BUDGET), "venue": venue, "hash": meta["hash"],
            "models": {k: {"windows": v, "summary": describe(v)} for k, v in models.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--venue", choices=("okx", "binance"), default="okx")
    args = parser.parse_args()
    json.dump(retest(args.folder, args.venue), sys.stdout, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()

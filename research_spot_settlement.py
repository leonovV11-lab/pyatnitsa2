"""Compare marked equity with actual simulated spot exits on complete Moscow weeks.

This module reads archived public data only. It cannot publish or trade.
"""
import argparse
import hashlib
import json
import math
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

from research_spot_challenge import KEY, btc_flows, btc_orders
from research_spot_forward import weekly_review
from research_spot_portfolio import (
    BUDGET,
    CASES,
    DAY,
    Decision,
    Tape,
    midnight,
    simulate,
)
from research_spot_replication import take
from research_spot_signals import RULES, decisions
from research_spot_sources import FLOW, Extra, load_spot, supplementary, verify_files
from research_spot_study import PERIODS
from weekly_goal import WEEKLY_CONTINUATION_PERCENT

POLICIES = ("carry", "calendar", "threshold")
QUOTE_ARCHIVE = "aca0e6102e6cc8a5c81d9074a300fb97ab3207275ddc619f4b4964bbafd719be"


def confirmed_flow(orders: dict[int, Decision], extra: Extra) -> dict[int, Decision]:
    """Keep original sizing and exits. Require rising aggressive spot buying for new entries."""
    columns = {asset: col for col, asset in enumerate(extra.liquid)}
    result = {}
    for day, row in orders.items():
        buy = tuple(asset for asset in row.buy if extra.spot[day, columns[asset]] > 0)
        result[day] = Decision(buy, row.keep)
    return result


def settled_weeks(weeks: list[dict]) -> list[bool]:
    """A sale of last week's inventory cannot demonstrate this week's closed profit."""
    return [
        not (w["holdings"] or (i and weeks[i-1]["holdings"]) or w["lost"] or "partial_days" in w)
        for i, w in enumerate(weeks)
    ]


def assess(ledger: dict) -> dict:
    review = weekly_review(ledger)
    weeks = ledger["weeks"]
    if review["partial_days"] or len(weeks) < 2:
        raise ValueError("Need at least two full weeks")
    eligible = settled_weeks(weeks)
    settled = [w["hit"] and ok for w, ok in zip(weeks, eligible, strict=True)]
    early = [w.get("early_signal") is not None for w in weeks]
    factors = sorted(w["end_nav"]/w["start_nav"] for w in weeks)
    return {
        "weeks": len(weeks), "hits": review["hits"], "settled_hits": sum(settled),
        "unsettled": len(weeks)-sum(eligible), "early": sum(early),
        "early_settled": sum(e and s for e, s in zip(early, settled, strict=True)),
        "max_gap": max((sum(1 for _ in group) for win, group in groupby(settled) if not win), default=0),
        "positive": review["positive_weeks"], "negative": sum(w["net"] < 0 for w in weeks),
        "idle": review["idle_weeks"], "entries": len(ledger["trades"]),
        "total": review["completed_return_pct"], "draw": ledger["drawdown"],
        "worst": review["worst_week_pct"], "ex_two": 100*(math.prod(factors[:-2])-1),
        "gross": math.fsum(w["gross"] for w in weeks), "cost": math.fsum(w["cost"] for w in weeks),
        "lost": sum(w["lost"] for w in weeks), "end_balance": weeks[-1]["end_nav"],
    }


def select_policy(period: str, summaries: dict[str, dict]) -> str | None:
    """Select once on the earlier years. Ineligible results leave cash as the fallback."""
    if period != "validation":
        raise ValueError("Only earlier data may select a policy")
    eligible = {}
    for name, cases in summaries.items():
        pair = cases["base"], cases["stress"]
        if all(row["ex_two"] > 0 and row["draw"] < 40 and row["entries"] >= 8 for row in pair):
            eligible[name] = (-min(row["settled_hits"] for row in pair), -min(row["ex_two"] for row in pair), name)
    return min(eligible, key=eligible.__getitem__, default=None)


def compare(tape: Tape, sample: Tape, extra: Extra, quotes: np.ndarray, period: str) -> dict:
    first, end = map(midnight, PERIODS[period])
    signals = decisions(tape, first, end, extra)
    candidates, control, _ = btc_orders(sample, quotes, first, end)
    studies = {
        "position": (tape, RULES["position"], signals["position"]),
        "position_flow": (tape, RULES["position"], confirmed_flow(signals["position"], extra)),
        "trio_price": (tape, RULES["trio_price"], signals["trio_price"]),
        "BTC_gate": (sample, RULES[KEY], candidates),
        "USDT_control": (sample, RULES[KEY], control),
    }
    records = {}
    for model, (market, rule, signals_by_day) in studies.items():
        for mode in POLICIES:
            cases = {}
            for scenario, fees in CASES.items():
                ledger = simulate(market, first, end, rule, signals_by_day, fees, weekly_exit=mode)
                ledger["summary"] = assess(ledger)
                cases[scenario] = ledger
            records[f"{model}/{mode}"] = cases
    return records


def run(folder: Path) -> dict:
    verify_files(folder, json.loads((folder/"edge-plan.json").read_bytes())["data"])
    with (folder/"challenge.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != QUOTE_ARCHIVE:
            raise ValueError("Unexpected quote archive")
    tape = load_spot(folder)
    extra = supplementary(folder, tape)
    sample = take(tape, tuple(tape.symbols.index(name) for name in FLOW))
    with np.load(folder/"challenge.npz", allow_pickle=False) as data:
        quotes = btc_flows(sample, dict(data))
    prior = compare(tape, sample, extra, quotes, "validation")
    summaries = {model: {k: record["summary"] for k, record in cases.items()} for model, cases in prior.items()}
    chosen = select_policy("validation", summaries)
    recent = compare(tape, sample, extra, quotes, "test")
    return {
        "target_pct": WEEKLY_CONTINUATION_PERCENT, "initial": float(BUDGET), "day_seconds": DAY,
        "selected": chosen, "periods": {"validation": prior, "test": recent},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    json.dump(run(parser.parse_args().folder), sys.stdout, sort_keys=True, allow_nan=False)

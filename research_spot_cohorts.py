"""Apply the same position rules to additional spot cohorts without re-tuning."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from research_spot_forward import dataset, weekly_review
from research_spot_portfolio import CASES, DAY, Decision, Tape, midnight, simulate
from research_spot_settlement import POLICIES, assess, confirmed_flow
from research_spot_signals import HISTORY, RULES, Screen
from research_spot_sources import (
    FLOW,
    FLOW_END,
    FOUR_HOURS,
    Extra,
    flow_change,
    positioning,
    verify_files,
)
from research_spot_study import PERIODS
from weekly_goal import WEEKLY_CONTINUATION_PERCENT

GROUPS = {"first": FLOW[3:6], "second": FLOW[6:9], "third": FLOW[9:12], "all": FLOW[3:]}
COLUMNS = ("obs_ts", "top_position", "top_account", "global_account", "taker_ratio", "oi_base", "oi_quote")
STOP = midnight("2026-12-19")


def cohort_orders(tape: Tape, spot: np.ndarray, crowd: np.ndarray,
                  cohort: tuple[str, ...], first: int) -> dict[str, dict[int, Decision]]:
    first_day = tape.index(first)
    n = tape.bars.shape[1]
    if (first_day < HISTORY or first_day >= n or cohort not in GROUPS.values() or tape.symbols != FLOW
            or spot.shape != (n, len(FLOW)) or crowd.shape != (n, len(FLOW)-3, 3)):
        raise ValueError("Unexpected instrument set, time grid or feature shape")
    ids = tuple(FLOW.index(symbol) for symbol in cohort)
    columns = [FLOW[3:].index(symbol) for symbol in cohort]
    # These rules never use perpetual trading volume. Missing fields remain unknown.
    views = Extra(tuple(range(len(FLOW))), ids, spot, np.full_like(spot, np.nan), crowd[:, columns])
    result: dict[str, dict[int, Decision]] = {"position": {}, "trio_price": {}}
    for day in range(first_day, n):
        frame = Screen(tape.bars[:, day-HISTORY:day], np.full(len(FLOW), HISTORY), FLOW.index("BTCUSDT"))
        orders = frame.derivatives(views, day)
        for model, schedule in result.items():
            schedule[day] = orders[model]
    result["position_flow"] = confirmed_flow(result["position"], views)
    return result


def observations(folder: Path, tape: Tape) -> tuple[np.ndarray, np.ndarray]:
    grid = tape.start + np.arange(tape.bars.shape[1])*DAY
    with np.load(folder/"extra-positions.npz", allow_pickle=False) as data:
        t = data["t"]
        if (set(data.files) != {"t", "columns", *FLOW[3:]} or tuple(data["columns"]) != COLUMNS
                or not np.array_equal(t, np.arange(midnight("2024-12-21")+10800, STOP+10800, FOUR_HOURS))):
            raise ValueError("Unexpected observation period or schema")
        crowd = np.stack([positioning(t, data[s], grid) for s in FLOW[3:]], axis=1)
    flows = []
    with (np.load(folder/"spot.npz", allow_pickle=False) as history,
          np.load(folder/"extra-spot.npz", allow_pickle=False) as tail):
        if set(history.files) != set(FLOW) or set(tail.files) != set(FLOW):
            raise ValueError("Missing flow histories")
        for symbol in FLOW:
            extension = tail[symbol]
            if (extension.ndim != 2 or extension.shape[1] != 10
                    or not np.array_equal(extension[:, 0], np.arange(FLOW_END, STOP-STOP%FOUR_HOURS, FOUR_HOURS))):
                raise ValueError("Incomplete four-hour extension")
            flows.append(flow_change(np.concatenate([history[symbol], extension]), grid))
    return np.column_stack(flows), crowd


def run(folder: Path) -> dict:
    verify_files(folder, json.loads((folder/"edge-plan.json").read_bytes())["data"])
    tape, _ = dataset(json.loads((folder/"forward-20261219.json").read_bytes()))
    first, end = map(midnight, PERIODS["test"])
    if tape.start != first-HISTORY*DAY or tape.index(STOP) != tape.bars.shape[1]:
        raise ValueError("Unexpected price history period")
    spot, crowd = observations(folder, tape)
    full = slice(tape.index(first), tape.index(end))
    days = np.isfinite(crowd[full]).all(axis=2).sum(axis=0)
    complete = dict(zip(FLOW[3:], map(int, days), strict=True))
    models, partial = {}, {}
    for group, symbols in GROUPS.items():
        orders = cohort_orders(tape, spot, crowd, symbols, first)
        for model, picks in orders.items():
            rule = RULES["position" if model == "position_flow" else model]
            for policy in POLICIES:
                rows = {}
                for scenario, fees in CASES.items():
                    ledger = simulate(tape, first, end, rule, picks, fees, weekly_exit=policy)
                    ledger["summary"] = assess(ledger)
                    rows[scenario] = ledger
                    if model == "position_flow" and policy == "carry" and scenario in ("base", "stress"):
                        extended = simulate(tape, first, STOP, rule, picks, fees, allow_partial=True)
                        if extended["daily"][:len(ledger["daily"])] != ledger["daily"]:
                            raise ValueError("New prices changed earlier balances")
                        tail = extended["weeks"][-1]
                        check = weekly_review(extended)
                        if (tail["hit"] or check["partial_days"] != 5
                                or check["hits"] != ledger["summary"]["hits"]):
                            raise ValueError("An incomplete interval changed weekly counts")
                        partial[f"{group}/{scenario}"] = tail
                models[f"{group}/{model}/{policy}"] = rows
    return {"target_pct": WEEKLY_CONTINUATION_PERCENT, "data_days": complete,
            "groups": GROUPS, "models": models, "partial": partial}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    json.dump(run(parser.parse_args().folder), sys.stdout, sort_keys=True, allow_nan=False)

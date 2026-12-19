"""One counterexample to +5% in every week for a specified class of blends.

The six indices were discovered retrospectively on the development sample.
This is a finite-set calculation, not a significance test or a universal return limit.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from research_relay_data import HISTORY, HOUR, OPEN, WEEK, Panel
from research_relay_features import GATES, SCORES, STEP
from research_relay_grid import GRID, SCHEDULES, Choices, Rule, calendar, choose
from research_relay_mix import split_paths
from research_relay_study import digest, load, manifest, sources, stage, write
from research_spot_portfolio import MSK, midnight
from weekly_goal import WEEKLY_PROFIT_TARGET

WITNESS = (33, 84, 101, 111, 121, 144)


def check_state(gates: np.ndarray, weeks: np.ndarray) -> None:
    if (
        weeks.ndim != 1
        or weeks.dtype.kind not in "iu"
        or len(weeks) < 2
        or len(set(weeks)) != len(weeks)
        or np.any(weeks < 0)
        or np.any(weeks >= gates.shape[1])
    ):
        raise ValueError("Invalid subset of development weeks")
    state = gates[[GATES.index("btc_up"), GATES.index("broad")]][:, weeks, 0]
    if not np.all(state == state[:, 0:1]):
        raise ValueError("These weeks do not share the same switching state")


def uniform_bounds(returns: np.ndarray) -> float:
    if (
        returns.ndim != 2
        or returns.shape[1] < 2
        or not len(returns)
        or not np.isfinite(returns).all()
        or np.any(returns < -1)
    ):
        raise ValueError("Expected finite weekly returns")
    # For any long-only weight vector, its minimum week cannot exceed its
    # average over a subset. That average is bounded by the best member mean.
    return max(0.0, float(returns.mean(axis=1).max()))


def envelope(factors: np.ndarray, proposals: np.ndarray, gates: np.ndarray) -> np.ndarray:
    """Independent rebuild. Start each week from the same unit of capital."""
    n = proposals.shape[1]
    result = np.ones((len(gates), len(proposals), n), dtype=np.float64)
    for i in range(factors.shape[1]):
        r = factors[np.arange(n), i, proposals[:, :, i]]
        result *= np.where(gates[:, None, :, i], r[None], 1.0)
    return result.reshape(-1, n) - 1.0


def verify(panels: list[Panel], z: Choices) -> dict:
    weeks = np.asarray(WITNESS)
    if (
        sum(p.weeks for p in panels) != 156
        or panels[0].first != midnight("2021-01-04")
        or not np.array_equal(z.ids, np.arange(SCORES))
    ):
        raise ValueError("Need the original training cohort and all rules")
    check_state(z.gates, weeks)
    upper = -1.0
    best = -1
    floor = -1.0
    tested = 0
    by_week = np.zeros(len(weeks))
    path = []
    offsets = np.cumsum([0] + [p.weeks for p in panels])
    for key, slot in enumerate(SCHEDULES):
        ticks = calendar(slot)
        factors = np.ones((len(weeks), len(ticks), len(panels[0].symbols) + 1))
        for w, week in enumerate(weeks):
            year = int(np.searchsorted(offsets, week, side="right") - 1)
            p = panels[year]
            clock = HISTORY + (week - offsets[year]) * WEEK + STEP * ticks + 1
            buys = p.x[clock, :, OPEN]
            sells = p.x[clock + slot.hold, :, OPEN]
            proceeds = np.nan_to_num(sells) * 0.9985 * 0.998
            spent = buys * 1.0015 * 1.002
            factors[w, :, 1:] = np.where(np.isfinite(spent), proceeds / spent, 1.0)
        returns = envelope(factors, z.picks[:, weeks][:, :, ticks], z.gates[:, weeks][:, :, ticks])
        tested += len(returns)
        by_week = np.maximum(by_week, returns.max(axis=0))
        floor = max(floor, float(returns.min(axis=1).max()))
        top = uniform_bounds(returns)
        if top > upper:
            leader = int(returns.mean(axis=1).argmax())
            best = key * len(GATES) * SCORES + leader
            path = returns[leader].tolist()
            upper = top
    if tested != GRID or not np.isclose(upper, np.mean(path), atol=1e-12):
        raise ValueError("Incomplete upper-bound calculation")
    rebuilt, _, _ = split_paths(np.array([best]), z, panels)
    np.testing.assert_allclose(rebuilt[0, weeks] - 1, path, rtol=0, atol=1e-12)
    if upper >= float(WEEKLY_PROFIT_TARGET):
        raise ValueError("This subset does not rule out the requested threshold")
    monday = panels[0].first
    return {
        "start_msk": [
            datetime.fromtimestamp(monday + int(w) * HOUR * WEEK, MSK).date().isoformat() for w in weeks
        ],
        "n": tested,
        "subset": list(WITNESS),
        "btc_up": bool(z.gates[1, weeks[0], 0]),
        "broad": bool(z.gates[3, weeks[0], 0]),
        "best_average": upper,
        "argmax": Rule.decode(best).describe(),
        "path": path,
        "best_floor_single": floor,
        "separate_week_maxima": by_week.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    file = args.run / "protocol.json"
    frozen = json.loads(file.read_bytes())
    if (
        frozen["code"] != sources()
        or frozen["data"] != manifest(args.data, stage("development"))
        or frozen["goal"] != int(100 * WEEKLY_PROFIT_TARGET)
    ):
        raise ValueError("Does not match the development run")
    panels = load(args.data, "development")
    result = verify(panels, choose(panels, np.arange(SCORES)))
    write(args.run / "bound.json", {"protocol": digest(file), **result})


if __name__ == "__main__":
    main()

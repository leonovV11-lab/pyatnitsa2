"""Paired counterfactuals. A purchase is made once per arm and sold two ways."""

from __future__ import annotations

import math

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_reclaim_watch import DECISIONS
from research_launch_response_target import HORIZON, RESERVE, exit_signal
from research_launch_universe_cash import MINIMUM, TIMEOUT, acquire, dispose

PAIRS = {"protect": "time", "immediate": "immediate_time", "reclaim": "reclaim_time"}
COLUMNS = (
    *DECISIONS,
    "arm",
    "status",
    "reason",
    "spent",
    "steps",
    "trigger",
    "proceeds",
    "left",
    "time_proceeds",
    "time_left",
)


def arms(kind):
    require(kind in ("immediate", "reclaim"), "unexpected decision")
    return ("protect", "immediate") if kind == "immediate" else ("reclaim",)


def sell(c, x, j, left):
    proceeds = []
    for k in range(j + c.lag, HORIZON):
        f = dispose(c, left, x[k])
        if f.steps:
            proceeds.append(f.cash)
            left -= f.steps
            if not left:
                break
    return math.fsum(proceeds), left


def paired(row, path: np.ndarray | None):
    require(path is None or path.shape == (HORIZON, 6), "incomplete path")
    out = []
    for key in arms(row["kind"]):
        z = {
            **row,
            "arm": key,
            "status": "censored",
            "reason": "",
            **dict.fromkeys(COLUMNS[len(DECISIONS) + 3 :]),
        }
        out.append(z)
        if path is None:
            continue
        c = TIMEOUT[key]
        reserve = min(RESERVE, c.cap * row["hour"])
        z.update(dict.fromkeys(COLUMNS[len(DECISIONS) + 3 :], 0))
        z["status"] = "reserve"
        if reserve < MINIMUM:
            continue
        buy = acquire(c, row["reference"], reserve, path[0], path[1])
        z["status"] = buy.status
        if buy.status != "bought":
            continue
        j, reason = exit_signal(path, buy.price, True)
        first = sell(c, path, j, buy.steps)
        later = first if j == c.lifetime else sell(c, path, c.lifetime, buy.steps)
        z.update(
            spent=-buy.cash,
            steps=buy.steps,
            reason=reason,
            trigger=row["tick"] + j,
            proceeds=first[0],
            left=first[1],
            time_proceeds=later[0],
            time_left=later[1],
        )
    return out


def details(rows):
    done = [r for r in rows if r["status"] == "bought"]
    delta = [r["time_proceeds"] - r["proceeds"] for r in done]
    change = math.fsum(delta)
    return {
        "count": len(rows),
        "known": sum(r["status"] != "censored" for r in rows),
        "bought": len(done),
        "better": sum(x > 1e-9 for x in delta),
        "worse": sum(x < -1e-9 for x in delta),
        "same": sum(abs(x) <= 1e-9 for x in delta),
        "profit": math.fsum(r["proceeds"] - r["spent"] for r in done),
        "time_profit": math.fsum(r["time_proceeds"] - r["spent"] for r in done),
        "change": change,
        "without_best": change - max(0.0, max(delta, default=0.0)),
        "unsold": sum(r["left"] > 0 for r in done),
        "time_unsold": sum(r["time_left"] > 0 for r in done),
    }


def compare(rows):
    return {arm: details([r for r in rows if r["arm"] == arm]) for arm in PAIRS}

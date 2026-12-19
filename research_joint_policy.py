"""Select actual basket pairs using the joint empirical return distribution before the decision."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations_with_replacement

import numpy as np

from research_experts_book import replay
from research_experts_data import Market, previous
from research_options_policy import N, baskets
from weekly_goal import WEEKLY_PROFIT_TARGET as GOAL

ACTIONS = tuple(combinations_with_replacement(range(-1, N), 2))
MODES = ("primary", "frequency", "lean", "mean")
HISTORY = 104
TAIL = 11


def library(p: Market) -> np.ndarray:
    return np.stack([baskets(p, w) for w in range(p.days // 7)])


def combine(offers: np.ndarray) -> np.ndarray:
    if (
        offers.ndim != 2
        or len(offers) != N
        or not np.isfinite(offers).all()
        or np.any(offers < 0)
        or np.any(offers > 0.5)
        or np.any(offers.sum(1) > 1)
        or np.any(np.count_nonzero(offers, axis=1) > 4)
    ):
        raise ValueError("Invalid cash mandates")
    data = np.vstack((offers, np.zeros((1, offers.shape[1]))))
    return np.stack([0.5 * (data[i] + data[j]) for i, j in ACTIONS])


@dataclass(frozen=True)
class Performance:
    result: np.ndarray
    hits: np.ndarray
    active: np.ndarray
    bad: np.ndarray
    trace: dict = field(default_factory=dict)

    def __post_init__(self):
        if (
            self.result.ndim != 2
            or self.result.shape[1] != len(ACTIONS)
            or not np.isfinite(self.result).all()
            or np.any(self.result < -1)
            or any(
                t.shape != self.result.shape or t.dtype != bool
                for t in (self.hits, self.active, self.bad)
            )
        ):
            raise ValueError("Invalid executed weekly results")
        for t in (self.result, self.hits, self.active, self.bad):
            t.flags.writeable = False


def assess(p: Market, offers: np.ndarray) -> Performance:
    """One continuously funded simulated portfolio per allocation, with full cost accounting."""
    n = p.days // 7
    if offers.shape != (n, N, len(p.names)):
        raise ValueError("Different asset panel or week count")
    for item in offers:
        combine(item)
    shape = (n, len(ACTIONS))
    result = np.zeros(shape)
    hits, active, bad = np.zeros((3, *shape), dtype=bool)
    observed = previous(p)
    trace: dict = {"base": [], "stress": []}
    for k, pair in enumerate(ACTIONS):
        targets = np.zeros((p.days, len(p.names)))
        for j in pair:
            if j >= 0:
                targets[::7] += 0.5 * offers[:, j]
        ordinary, delayed = [
            replay(p, targets, key, "mondays", observed)["weeks"]
            for key in ("base", "stress")
        ]
        trace["base"].append(ordinary)
        trace["stress"].append(delayed)
        for w, (a, b) in enumerate(zip(ordinary, delayed, strict=True)):
            result[w, k] = min(a["ratio"], b["ratio"])
            hits[w, k] = a["hit"] and b["hit"]
            active[w, k] = a["exposed"] and b["exposed"]
            bad[w, k] = a["lost"] or b["lost"] or a["uncertain"] or b["uncertain"]
    return Performance(result, hits, active, bad, trace)


def score(
    p: Performance, w: int, choices: np.ndarray, last: np.ndarray, mode: str
) -> np.ndarray:
    if (
        mode not in MODES
        or not HISTORY <= w < len(p.result)
        or choices.shape != (len(ACTIONS), len(last))
    ):
        raise ValueError("Unregistered scoring window or action set")
    take = slice(w - HISTORY, w)
    r = p.result[take]
    hit = p.hits[take].mean(axis=0)
    eligible = (p.active[take].sum(axis=0) >= 26) & ~p.bad[take].any(axis=0)
    if mode == "frequency":
        grade = hit.copy()
    else:
        ordered = np.sort(r, axis=0)
        worst = -np.minimum(0, ordered[:TAIL]).mean(axis=0)
        turnover = np.abs(choices - last[None]).sum(axis=1)
        if mode != "mean":
            ordered[-2:] = np.minimum(ordered[-2:], 0)
        grade = ordered.mean(0) + 0.025 * (hit - (r <= -float(GOAL)).mean(0))
        if mode != "lean":
            grade -= 0.1 * worst + 0.0035 * turnover
    grade[~eligible] = -np.inf
    grade[0] = 0
    return grade


def route(
    p: Performance, offers: np.ndarray, first: int, mode: str
) -> tuple[np.ndarray, list[int]]:
    if (
        not HISTORY <= first < len(p.result)
        or offers.ndim != 3
        or offers.shape[:2] != (len(p.result), N)
        or mode not in MODES
    ):
        raise ValueError("Insufficient prior weeks or invalid mandate panel")
    last = np.zeros(offers.shape[2])
    series = []
    codes = []
    for w in range(first, len(p.result)):
        table = combine(offers[w])
        grades = score(p, w, table, last, mode)
        k = int(np.argmax(grades))
        last = table[k]
        series.append(last)
        codes.append(k)
    return np.stack(series), codes

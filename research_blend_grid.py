"""An optimistic linear diagnostic on fixed performance paths, without trading or account access."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from itertools import combinations, islice

import numpy as np

from weekly_goal import WEEKLY_PROFIT_TARGET

UNIT = 10**9
GOAL = int(WEEKLY_PROFIT_TARGET * UNIT)
CASES = ("base", "stress")
STEPS = 20
BATCH = 4096


def quantize(x: float) -> int:
    if not math.isfinite(x) or x < -1:
        raise ValueError("Invalid weekly return")
    return int((Decimal(str(x)) * UNIT).to_integral_value(rounding=ROUND_FLOOR))


@dataclass(frozen=True)
class Panel:
    returns: np.ndarray
    bad: np.ndarray

    def __post_init__(self):
        a, b = self.returns, self.bad
        if (
            a.ndim != 3
            or a.shape[0] != 2
            or a.shape[1] < 2
            or a.shape[2] < 3
            or a.dtype != np.int64
            or b.shape != a.shape
            or b.dtype != bool
            or np.any(a < -UNIT)
            or np.any(a > 2**52 // STEPS)
            or np.any(a[:, -1])
            or np.any(b[:, -1])
        ):
            raise ValueError("Expected two scenarios and an explicit cash leg")
        a.flags.writeable = False
        b.flags.writeable = False

    @property
    def shape(self):
        return self.returns.shape[1:]


def allocations(legs: int, steps: int, batch: int):
    """Integer compositions in lexicographic order, cash being the residual final weight."""
    if not 2 <= legs <= 100 or not 1 <= steps <= STEPS or batch < 1:
        raise ValueError("Invalid grid")
    stream = combinations(range(legs + steps - 1), legs - 1)
    dtype = np.dtype((np.int16, legs - 1))
    while True:
        cuts = np.fromiter(islice(stream, batch), dtype=dtype)
        if not len(cuts):
            break
        yield (
            np.diff(
                cuts, axis=1, prepend=np.int16(-1), append=np.int16(legs + steps - 1)
            )
            - 1
        )


def combine(p: Panel, weights: np.ndarray):
    legs, n = p.shape
    if (
        weights.ndim != 2
        or len(weights) == 0
        or weights.shape[1] != legs
        or weights.dtype.kind not in "ui"
        or np.any(weights < 0)
        or np.any(weights > STEPS)
    ):
        raise ValueError("Invalid integer weights")
    all_steps = weights.sum(axis=1)
    k = int(all_steps[0])
    if not 1 <= k <= STEPS or (all_steps != k).any():
        raise ValueError("Weights do not spend a common budget")
    # Integer-weighted sums are exact in binary64 within the bounds checked above.
    shares = weights.astype(float)
    pay = shares @ p.returns.reshape((2, legs, n)).astype(float)
    if p.bad.any():
        blocked = shares @ p.bad.astype(float) > 0
    else:
        blocked = np.zeros(pay.shape, bool)
    return pay, blocked, k


def evaluate(p: Panel, weights: list[int]) -> dict:
    raw, bad, k = combine(p, np.asarray([weights]))
    result = {}
    for c, key in enumerate(CASES):
        r = raw[c, 0] / (UNIT * k)
        mask = bad[c, 0]
        goal = (raw[c, 0] >= GOAL * k) & ~mask
        nav = np.r_[1.0, np.cumprod(1 + r)]
        result[key] = {
            "returns": r.tolist(),
            "goal": goal.tolist(),
            "hits": int(goal.sum()),
            "unsafe": int(mask.sum()),
            "negative": int((r < 0).sum()),
            "n": len(r),
            "total": float(nav[-1] - 1),
            "geometric": float(nav[-1] ** (1 / len(r)) - 1),
            "worst": float(np.min(r)),
            "best": float(np.max(r)),
            "adjusted": float(np.prod(1 + np.sort(r)[:-2]) - 1),
            "draw": float(np.max(1 - nav / np.maximum.accumulate(nav))),
        }
    return result


def hindsight(p: Panel) -> dict:
    """Every nonnegative fully funded linear combination is bounded by the largest element."""
    result = {}
    for c, key in enumerate(CASES):
        a = p.returns[c]
        best = a.max(axis=0)
        hits = best >= GOAL
        result[key] = {
            "possible": int(hits.sum()),
            "settled": int(((a >= GOAL) & ~p.bad[c]).any(axis=0).sum()),
            "shortfall": np.flatnonzero(~hits).tolist(),
            "best": (best / UNIT).tolist(),
            "leader": a.argmax(axis=0).tolist(),
        }
    return result


def scores(p: Panel, w: np.ndarray) -> np.ndarray:
    pay, blocked, k = combine(p, w)
    hits = ((pay >= GOAL * k) & ~blocked).sum(axis=2).min(axis=0)
    pay /= UNIT * k
    pay += 1
    # Rank by the worse scenario, after removing each scenario's own best two weeks.
    path = np.cumprod(pay, axis=2)
    if not np.isfinite(path).all():
        raise ValueError("Return path outside supported range")
    final = path[:, :, -1].copy()
    top = np.maximum.accumulate(path, axis=2)
    np.maximum(top, 1.0, out=top)
    path /= top
    draw = 1.0 - path.min(axis=(0, 2))
    del top, path
    pay.partition(-2, axis=2)
    robust = np.prod(pay[:, :, :-2], axis=2).min(axis=0) - 1
    low = final.min(axis=0) - 1
    draw, robust, low = (np.round(z, 10) for z in (draw, robust, low))
    tier = np.where(
        (draw < 0.35) & (low >= 0),
        1 + (low > 0).astype(int) + (robust > 0).astype(int),
        0,
    )
    return np.column_stack((tier, hits, robust, -draw, low))


def search(p: Panel, steps: int = STEPS, batch: int = BATCH) -> dict:
    legs, n = p.shape
    seen = every = highest = 0
    counts = np.zeros(4, np.int64)
    winner = None
    leader = []
    code = -1
    for w in allocations(legs, steps, batch):
        ranks = scores(p, w)
        counts += np.bincount(ranks[:, 0].astype(int), minlength=4)
        every += int((ranks[:, 1] == n).sum())
        highest = max(highest, int(ranks[:, 1].max()))
        # Keep the first enumerated code on a complete tie.
        many = np.arange(len(w))
        for col in ranks.T:
            vals = col[many]
            many = many[vals == vals.max()]
            if len(many) == 1:
                break
        i = int(many[0])
        score = tuple(ranks[i].tolist())
        if winner is None or score > winner:
            leader = w[i].tolist()
            code = seen + i
            winner = score
        seen += len(w)
    if seen != math.comb(steps + legs - 1, legs - 1) or not leader or winner is None:
        raise RuntimeError("Incomplete enumeration")
    return {
        "tested": seen,
        "steps": steps,
        "weights": leader,
        "code": code,
        "rank": list(winner),
        "tiers": counts.tolist(),
        "both_every": every,
        "best_minimum_hits": highest,
        "result": evaluate(p, leader),
    }

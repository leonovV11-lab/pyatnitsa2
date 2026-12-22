"""Exhaustive majority rules with a repeat of the whole first-stage scan on block permutations."""

from __future__ import annotations

from itertools import combinations, permutations, product

import numpy as np

from weekly_goal import WEEKLY_PROFIT_TARGET

DAYS = (3, 7, 14, 21, 35, 56)
FACTORS = (
    "btc_return",
    "eth_return",
    "eth_beats_btc",
    "positive_breadth",
    "beats_btc",
    "large_beats_small",
    "btc_above_mean",
    "positive_days",
    "btc_volatility_easing",
    "dispersion_easing",
    "turnover_rising",
    "btc_volume_share_rising",
    "btc_range_top",
    "range_breadth",
    "volume_breadth",
    "leaders_persist",
    "alt_volatility_easing",
)
BUCKETS = ("accumulation", "retracement", "resilience")
N = 208
COLUMNS = len(FACTORS) * 12
SCALE = 100_000
SEED = 122214
BLOCK = 4
PERMUTATIONS = 99


def ballots() -> np.ndarray:
    triple = np.asarray(list(combinations(range(len(FACTORS)), 3)), dtype=np.int16)
    variant = np.asarray(list(product(range(12), repeat=3)), dtype=np.int16)
    return (triple[:, None, :] * 12 + variant[None, :, :]).reshape(-1, 3)


def check(g: np.ndarray):
    if (
        g.ndim != 2
        or g.shape[1] != 3
        or not len(g)
        or g.dtype.kind not in "iu"
        or (g < 0).any()
        or (g >= COLUMNS).any()
        or np.any(g[:, 1:] // 12 <= g[:, :-1] // 12)
    ):
        raise ValueError("Require three different ordered vote families")


def describe(row: np.ndarray) -> list[dict]:
    check(row[None, :])
    return [
        {
            "factor": FACTORS[int(i) // 12],
            "days": DAYS[(int(i) % 12) // 2],
            "invert": bool(i % 2),
        }
        for i in row
    ]


def permits(bits: np.ndarray, ready: np.ndarray, g: np.ndarray) -> np.ndarray:
    check(g)
    if (
        bits.shape != (len(ready), COLUMNS)
        or ready.ndim != 1
        or bits.dtype != bool
        or ready.dtype != bool
    ):
        raise ValueError("Invalid history")
    a, b, c = (bits.T[index] for index in g.T)
    return ((a & b) | ((a | b) & c)) & ready


def reorder() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    groups = np.arange(N).reshape(-1, BLOCK)
    a = np.stack(
        [groups, *[groups[rng.permutation(len(groups))] for _ in range(PERMUTATIONS)]]
    )
    return a.reshape(-1, N)


def utility(returns: np.ndarray, hits: np.ndarray) -> np.ndarray:
    if (
        returns.ndim < 2
        or returns.shape[0] != 2
        or returns.shape != hits.shape
        or hits.dtype != bool
        or not np.isfinite(returns).all()
        or np.any(returns < -1.0)
        or np.any(hits & (returns < float(WEEKLY_PROFIT_TARGET)))
    ):
        raise ValueError("Inconsistent execution outcomes")
    worst = returns.min(0)
    value = np.where(worst > 0, np.minimum(worst, 0.10), worst * 1.25)
    return np.rint(SCALE * (value + 0.01 * hits.all(0))).astype(np.int64)


def scan(
    bits: np.ndarray,
    ready: np.ndarray,
    pay: np.ndarray,
    orders: np.ndarray,
    rules: np.ndarray,
    chunk: int = 4096,
) -> dict:
    """Integer utility units fit exactly in a float64 dot product even at the largest loss."""
    if (
        ready.shape != (N,)
        or pay.shape != (3, N)
        or pay.dtype.kind != "i"
        or np.any(pay < -125000)
        or np.any(pay > 11000)
        or orders.ndim != 2
        or not len(orders)
        or orders.shape[1] != N
        or orders.dtype.kind not in "iu"
        or not np.array_equal(orders[0], np.arange(N))
        or np.any(np.sort(orders, axis=1) != np.arange(N))
        or np.any(np.diff(orders.astype(np.int64).reshape(-1, BLOCK), axis=1) != 1)
        or len(orders) != len(np.unique(orders, axis=0))
        or chunk < 1
    ):
        raise ValueError("Invalid translated outcome panel")
    check(rules)
    # Columns in order (permutation, basket), all assets move together.
    weights = np.ascontiguousarray(
        pay[:, orders].transpose(2, 1, 0).reshape(N, -1), dtype=np.float64
    )
    best = np.full(weights.shape[1], -np.inf)
    winners = np.full(len(best), -1, dtype=np.int64)
    total = 0
    history = np.empty((len(rules), N // 8), dtype=np.uint8)
    included = np.zeros(len(rules), dtype=bool)
    for start in range(0, len(rules), chunk):
        enabled = permits(bits, ready, rules[start : start + chunk])
        valid = np.flatnonzero(
            (enabled.sum(1) >= 52) & (enabled.reshape(-1, 4, 52).sum(2).min(1) >= 8)
        )
        history[start : start + len(enabled)] = np.packbits(enabled, axis=1)
        if not len(valid):
            continue
        masks = enabled[valid]
        included[start + valid] = True
        total += len(valid)
        out = masks.astype(np.float64) @ weights
        ix = np.argmax(out, axis=0)
        mx = out[ix, np.arange(len(ix))]
        changed = mx > best
        best[changed] = mx[changed]
        winners[changed] = start + valid[ix[changed]]
    if not total or (winners < 0).any():
        raise ValueError("No rules with enough active weeks")
    scores = best.astype(np.int64).reshape(-1, 3)
    global_scores = scores.max(axis=1)
    packed = history.view(np.dtype((np.void, N // 8)))[:, 0]
    n = len(np.unique(packed[included]))
    return {
        "tested": len(rules),
        "eligible": total,
        "distinct": n,
        "distinct_all": len(np.unique(packed)),
        "combinations": 3 * len(rules),
        "score": scores.tolist(),
        "index": winners.reshape(-1, 3).tolist(),
        "tail": np.mean(scores >= scores[0], axis=0).tolist(),
        "global_tail": float(np.mean(global_scores >= global_scores[0])),
        "levels": np.quantile(global_scores, [0.5, 0.9, 0.95, 1]).tolist(),
    }


def choose_path(active: np.ndarray, priority: list[int]) -> np.ndarray:
    if (
        sorted(priority) != [0, 1, 2]
        or active.ndim != 2
        or active.shape[0] != 3
        or active.dtype != bool
    ):
        raise ValueError("Need three rules and one priority per basket")
    paths = [np.where(a, i, -1) for i, a in enumerate(active)]
    for order in permutations(range(3)):
        paths.append(np.select([active[i] for i in order], list(order), -1))
    multi = np.select([active[i] for i in priority], priority, -1)
    paths.append(np.where(active.sum(0) >= 2, multi, -1))
    return np.stack(paths)

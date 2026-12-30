"""Isolated virtual V24 ledgers. Orders only reserve pre-decision cash.

All variants commit to the same first two, without filling a skipped slot
with a lower ranked coin. The fixed variant preserves the V23 nominal cap.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from research_launch_adaptive_book import MAX_HELD, MAX_NEW
from research_launch_adaptive_data import WARM_COUNT
from research_launch_adaptive_features import HOUR, STEP, View
from research_launch_adaptive_verify import require
from research_launch_barrier_event import BarrierBook
from research_launch_day_source import DAY
from research_launch_flow_controls import at
from research_launch_flow_history import Panel

ARMS = ("stable", "raw", "local", "fixed", "stress")
LOOKUP = {
    "stable": "rank",
    "stress": "rank",
    "fixed": "rank",
    "raw": "raw_rank",
    "local": "local_rank",
}
FORECAST = ("expected", "p_win", "p_hit", "p_fill")
KEYS = (
    "tick",
    "asset",
    "price",
    "limit",
    "hour",
    "trail",
    "beta",
    "x",
    "refit",
    "regime",
    "allowed",
    "rank",
    "raw_rank",
    "local_rank",
    *FORECAST,
)


class Resilient(BarrierBook):
    def __init__(self, variant, names, grids, start, stop):
        if variant not in ARMS:
            raise ValueError("unknown test policy")
        super().__init__(
            "stress" if variant == "stress" else "main", names, grids, start, stop
        )
        self.variant = variant

    def plan(self, q: View, est: dict):
        if q.tick >= self.stop - HOUR:
            return []
        ranks = est["rank"]
        chosen = np.flatnonzero(ranks)
        if (
            len(chosen) > MAX_NEW
            or ranks.shape != q.ids.shape
            or not np.array_equal(np.sort(ranks[chosen]), np.arange(1, len(chosen) + 1))
            or not np.array_equal(q.ids, np.unique(q.ids))
            or np.any((q.ids < 0) | (q.ids >= len(self.names)))
        ):
            raise ValueError("invalid planned ranks")
        cash = self.cash
        slots = []
        cap = 0.1 * self.curve[-1]
        if self.variant == "fixed":
            cap = min(cap, 100.0)
        for idx in chosen[np.argsort(ranks[chosen], kind="stable")]:
            if len(self.held) + len(slots) >= MAX_HELD:
                break
            coin = int(q.ids[idx])
            tail = (
                float(self.tail.get(coin, 0) * self.grids[coin].lot)
                * q.price[idx]
                * 1.005
            )
            reserve = float(min(cap - tail, q.limit[idx], cash))
            if not math.isfinite(reserve) or not math.isfinite(q.limit[idx]):
                raise ValueError("invalid capital")
            if coin in self.held or reserve < self.costs.minimum:
                self.skipped += 1
                continue
            slots.append((int(idx), reserve, int(ranks[idx])))
            cash -= reserve
        if cash < 0:
            raise ArithmeticError("overspent available capital")
        return slots


def restrict(z):
    return {k: z[k] for k in KEYS}


def decisions(z, name, sl):
    return {"rank": z[LOOKUP[name]][sl], **{k: z[k][sl] for k in FORECAST}}


def validate(z, start, stop, size):
    t = z["tick"]
    ids = z["asset"]
    n = len(t)
    require(
        stop > start
        and (stop - start) % DAY == 0
        and all(len(v) == n for v in z.values()),
        "unaligned forecast size",
    )
    require(
        t.dtype.kind in "iu"
        and ids.dtype.kind in "iu"
        and np.all((t >= start) & (t < stop) & (t % STEP == 0))
        and np.all((ids >= 0) & (ids < size))
        and np.all(np.diff(t.astype(np.int64) * size + ids) > 0),
        "unordered opportunities",
    )
    require(
        np.array_equal(z["refit"], start + (t - start) // DAY * DAY),
        "changed model cutoff",
    )
    for k in ("regime", "allowed"):
        require(np.isin(z[k], (0, 1)).all(), "invalid switch")
    require(
        np.all((np.diff(z["allowed"]) == 0) | (np.diff(z["refit"]) != 0))
        and np.all((np.diff(z["regime"]) == 0) | (np.diff(t) != 0)),
        "intraday policy drift",
    )
    require(
        np.array_equal(z["raw_rank"], z["local_rank"] * z["regime"])
        and np.array_equal(z["rank"], z["raw_rank"] * z["allowed"]),
        "misapplied gate",
    )
    for k in ("price", "limit"):
        require(np.isfinite(z[k]).all() and np.all(z[k] > 0), "nonpositive quote")
    for k in ("p_win", "p_hit", "p_fill"):
        v = z[k]
        require((np.isnan(v) | ((v >= 0) & (v <= 1))).all(), "invalid estimate")
    require(
        (z["expected"][z["rank"] > 0] > 0).all(), "nonpositive filtered expectation"
    )


def replay(
    start: int,
    stop: int,
    segments: Iterable[Panel],
    predictions: dict,
    names: tuple[str, ...],
):
    z = restrict(predictions)
    validate(z, start, stop, len(names))
    books: dict[str, Resilient] = {}
    terms = None
    cursor = start
    for panel in segments:
        if (
            panel.names != names
            or panel.start != cursor
            or not cursor < panel.stop <= stop
            or (panel.stop - cursor) % DAY
            or panel.raw.shape != (WARM_COUNT + panel.stop - cursor, len(names), 7)
        ):
            raise ValueError("bad historical segment")
        if not books:
            terms = panel.grids
            books = {k: Resilient(k, names, terms, start, stop) for k in ARMS}
        require(terms == panel.grids, "changed grid")
        for t in range(cursor, panel.stop, STEP):
            q, sl = at(z, t, names)
            offset = t - panel.start + WARM_COUNT
            frame = panel.raw[offset : offset + STEP]
            for k, b in books.items():
                b.step(q, decisions(z, k, sl), frame)
        cursor = panel.stop
        del panel
    require(cursor == stop, "unfinished history")
    return books

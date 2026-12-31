"""All-asset turnover shock signals. Decisions at t see bars strictly before t.

The masks use sliding windows of fixed length. No price imputation and no
daily reset of the cooldown. Outcomes are measured by a separate function.
"""

from __future__ import annotations

import math

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_universe_features import DAY, HOUR

LIFE = 6 * HOUR
FAST = 3
PRE = DAY - FAST
EVENT_FIELDS = (
    "tick",
    "symbol",
    "reference",
    "hour",
    "day",
    "ratio",
    "change",
    "prior_high",
    "rank",
    "decision",
    "old_ok",
)
OUTCOME_FIELDS = (
    "tick",
    "symbol",
    "one_hour",
    "six_hours",
    "first",
    "best_close",
    "worst_close",
)


def sums(z: np.ndarray, length: int):
    """Time-major, no cancellation of large unrelated preceding volumes."""
    return np.lib.stride_tricks.sliding_window_view(z, length, axis=0).sum(axis=-1)


def screens(a: np.ndarray, n: int):
    # The last row belongs to the final execution window, never a decision.
    q = np.ascontiguousarray(a[: DAY + n - 1, :, 5])
    full = sums(np.isfinite(q), DAY) == DAY
    day_live = sums(q > 0, DAY) >= 24
    active = full & day_live
    tail = q[PRE:]
    live = active & (sums(tail > 0, FAST) == FAST)
    past = sums(q[:-FAST], PRE)
    current = sums(tail, FAST)
    surge = live & (past > 0) & (current * (PRE // FAST) >= 4 * past)
    close = a[DAY - 1 : DAY + n - 1, :, 3]
    rising = surge & (close >= 1.02 * a[PRE - 1 : PRE + n - 1, :, 3])
    return full, active, live, surge, rising


def scan(
    start: int, names: tuple[str, ...], x: np.ndarray, n: int, last: dict[int, int]
):
    require(
        n > 0
        and tuple(sorted(set(names))) == names
        and len(names) > 0
        and x.ndim == 3
        and x.shape[1:] == (len(names), 6)
        and len(x) >= DAY + n,
        "incomplete cross-section",
    )
    masks = screens(x, n)
    counts = [z.sum(axis=1) for z in masks]
    keys = ("full", "active", "live", "surge", "rising")
    for offset in range(n):
        t = start + offset
        j = DAY + offset
        cuts = {
            "tick": t,
            **{k: int(c[offset]) for k, c in zip(keys, counts, strict=True)},
        }
        rows = []
        through = 0
        for raw in np.flatnonzero(masks[-1][offset]):
            i = int(raw)
            prior = float(np.max(x[j - FAST - LIFE : j - FAST, i, 1]))
            _, hi, lo, price, _, _ = x[j - 1, i]
            if price <= prior:
                continue
            through += 1
            if hi <= lo or price < 0.5 * (lo + hi):
                continue
            prev = x[j - DAY : j, i, 5]
            hour = math.fsum(prev[-HOUR:])
            day = math.fsum(prev)
            ratio = (PRE // FAST) * math.fsum(prev[-FAST:]) / math.fsum(prev[:-FAST])
            rows.append(
                (
                    i,
                    {
                        "tick": t,
                        "symbol": names[i],
                        "reference": float(price),
                        "hour": hour,
                        "day": day,
                        "ratio": ratio,
                        "change": float(price / x[j - FAST - 1, i, 3] - 1),
                        "prior_high": prior,
                        "rank": 0,
                        "decision": "cooldown",
                        "old_ok": int(hour >= 20000 and day >= 500000),
                    },
                )
            )
        rows.sort(key=lambda pair: (-pair[1]["ratio"], pair[1]["symbol"]))
        eligible = 0
        for i, event in rows:
            if i in last and t - last[i] < LIFE:
                continue
            eligible += 1
            event["rank"] = eligible
            event["decision"] = "rank"
            if eligible <= 2:
                event["decision"] = "alert"
                last[i] = t
        cuts.update(
            breakout=through,
            upper=len(rows),
            eligible=eligible,
            alerts=min(2, eligible),
        )
        yield cuts, [event for _, event in rows]


def apply(t: int, events, idx, books):
    for p in events:
        if p["decision"] != "alert":
            continue
        for k, b in books.items():
            if k != "old" or p["old_ok"]:
                b.request(t, idx[p["symbol"]], p["reference"], p["hour"])


def outcome(price: float, forward: np.ndarray):
    """Descriptive changes after the alert, with dead endpoint censoring.

    First passage uses active closes. Intrabar extrema are never executions.
    """
    z = forward[:LIFE]
    live = z[:, 4] > 0

    def change(n):
        if len(z) < n or not live[n - 1] or not np.isfinite(z[:n, 3]).all():
            return None
        return float(z[n - 1, 3] / price - 1)

    r6 = change(LIFE)
    out = {
        "one_hour": change(HOUR),
        "six_hours": r6,
        "first": "unknown",
        "best_close": None,
        "worst_close": None,
    }
    if r6 is not None:
        p = z[live, 3]
        hit = np.flatnonzero((p >= 1.05 * price) | (p <= 0.97 * price))
        out.update(
            first=("up" if p[hit[0]] > price else "down") if len(hit) else "neither",
            best_close=float(p.max() / price - 1),
            worst_close=float(p.min() / price - 1),
        )
    return out

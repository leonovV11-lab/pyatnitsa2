"""Cross-sectional downside shocks with turnover and recovery controls."""

from __future__ import annotations

import math
import statistics

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_lag_features import FRICTION, masks
from research_launch_universe_features import DAY, HOUR

KINDS = ("shock", "flow", "bounce", "plain")
CUTS = ("tick", "liquid", "wide", *KINDS, "universe")
FIELDS = (
    "tick",
    "kind",
    "rank",
    "symbol",
    "reference",
    "hour",
    "quartile",
    "market",
    "move",
    "noise",
    "gap",
    "score",
    "volume",
    "wick",
    "vwap",
    "surge",
    "rebound",
)
HOLD = 2 * HOUR


def details(x, market, move):
    samples = x[HOUR - 1 :: HOUR, 3]
    # The current hour is excluded from both historical baselines.
    returns = np.log(samples[1:-1] / samples[:-2])
    noise = 2 * float(np.median(np.abs(returns)))
    gap = market - move
    score = gap - max(noise, 3 * FRICTION)
    if score <= 0:
        return None
    hourly = [math.fsum(a) for a in x[:, 5].reshape(24, HOUR)]
    hour = hourly[-1]
    level = sorted(hourly)[5]
    require(
        hour >= 20000 and level >= 1000 and math.fsum(x[:, 5]) >= 500000,
        "inconsistent exposure",
    )
    volume = statistics.median(hourly[:-1])
    wick = 0.0
    for a in x[-3:]:
        o, h, low, c = map(float, a[:4])
        if h > low:
            wick = max(wick, (min(o, c) - low) / (h - low))
    vwap = math.fsum(x[-3:, 5]) / math.fsum(x[-3:, 4])
    close = float(x[-1, 3])
    return {
        "reference": close,
        "hour": hour,
        "quartile": level,
        "market": market,
        "move": move,
        "noise": noise,
        "gap": gap,
        "score": score,
        "volume": volume,
        "wick": wick,
        "vwap": vwap,
        "surge": int(hour >= 2 * volume),
        "rebound": int(
            wick >= 1 / 3 - 1e-12 and close > float(x[-2, 3]) and close > vwap
        ),
    }


class Selection:
    def __init__(self, names):
        require(tuple(sorted(set(names))) == names, "unordered market")
        self.names = names
        self.last = {k: {} for k in KINDS}

    def choose(self, t, offset, history, eligible):
        require(
            0 <= offset < DAY
            and history.shape == (DAY, len(self.names), 6)
            and eligible.shape == (len(self.names),),
            "future or missing bars",
        )
        ids = np.flatnonzero(eligible)
        cut = {
            "tick": t,
            "liquid": len(ids),
            "wide": int(len(ids) >= 10),
            **dict.fromkeys(KINDS, 0),
            "universe": np.packbits(eligible, bitorder="little").tobytes().hex(),
        }
        rows = []
        if len(ids) < 10 or offset > DAY - HOUR - HOLD:
            return cut, rows
        one = np.log(history[-1, ids, 3] / history[-1 - HOUR, ids, 3])
        if one.min() >= -2 * FRICTION:
            return cut, rows
        market = float(np.median(one))
        candidates = []
        for j in np.flatnonzero((one < -2 * FRICTION) & (market - one > 3 * FRICTION)):
            i = int(ids[j])
            if all(t - self.last[key].get(i, t - HOLD) < HOLD for key in KINDS):
                continue
            r = details(history[:, i], market, float(one[j]))
            if r is not None:
                candidates.append((i, r))
        candidates.sort(key=lambda ir: (-ir[1]["score"], self.names[ir[0]]))
        for key in KINDS:
            for i, r in candidates:
                if (
                    (key in ("shock", "flow") and not r["surge"])
                    or (key in ("shock", "bounce") and not r["rebound"])
                    or t - self.last[key].get(i, t - HOLD) < HOLD
                ):
                    continue
                self.last[key][i] = t
                cut[key] += 1
                rows.append(
                    {
                        "tick": t,
                        "kind": key,
                        "rank": cut[key],
                        "symbol": self.names[i],
                        **r,
                    }
                )
                if cut[key] >= 2:
                    break
        return cut, rows


def scan(start, x, engine):
    allowed = masks(x)
    for j in range(DAY):
        yield engine.choose(start + j, j, x[j : j + DAY], allowed[j])

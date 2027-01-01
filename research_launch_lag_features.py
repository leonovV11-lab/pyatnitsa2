"""V35. All decisions use data through the most recent *closed* bar."""

from __future__ import annotations

import math

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_fixed_limits import quartile
from research_launch_universe_features import DAY, HOUR

BTC = "BTC-USDT"
KINDS = ("lag", "simple", "leader")
FRICTION = math.log((1 + 0.0015) / ((1 - 0.0015) * (1 - 0.002) ** 2))
FIELDS = (
    "tick",
    "kind",
    "rank",
    "symbol",
    "reference",
    "hour",
    "quartile",
    "beta",
    "btc",
    "move",
    "fast",
    "noise",
    "gap",
    "score",
)
CUTS = ("tick", "liquid", "btc_ok", "wide", *KINDS, "universe")


def masks(x):
    """Admissible at offset j uses only rows [j,j+288).

    Sum nonnegative, disjoint slices directly, avoiding cancellation when
    a large volume spike precedes a small interval. Near the three trading
    boundaries recheck with exact, correctly rounded summations.
    """
    require(
        x.ndim == 3 and x.shape[0] == 2 * DAY and x.shape[2] == 6, "unexpected tape"
    )
    close = x[:-1, :, 3]
    q = x[:-1, :, 5]
    ok = np.isfinite(close) & (close > 0) & np.isfinite(q) & (q >= 0)
    v = np.where(ok, q, 0)
    # 564 past hours, one ending at each possible five-minute offset.
    size = len(v) - HOUR + 1
    hours = np.zeros((size, v.shape[1]))
    complete = np.ones(hours.shape, dtype=bool)
    active = complete.copy()
    for i in range(HOUR):
        part = slice(i, i + size)
        hours += v[part]
        complete &= ok[part]
        active &= v[part] > 0
    near = np.abs(hours - 1000) < 1e-8
    for i, j in zip(*np.nonzero(near), strict=True):
        hours[i, j] = math.fsum(v[i : i + HOUR, j])
    recent = hours[-DAY:]
    allowed = active[-DAY:].copy()
    total = np.zeros_like(recent)
    low = np.zeros_like(recent, dtype=np.uint8)
    for i in range(0, DAY, HOUR):
        sl = slice(i, i + DAY)
        allowed &= complete[sl]
        total += hours[sl]
        low += hours[sl] < 1000
    for i, j in zip(*np.nonzero(np.abs(total - 500000) < 1e-7), strict=True):
        total[i, j] = math.fsum(v[i : i + DAY, j])
    for i, j in zip(*np.nonzero(np.abs(recent - 20000) < 1e-8), strict=True):
        recent[i, j] = math.fsum(v[i + DAY - HOUR : i + DAY, j])
    return allowed & (total >= 500000) & (recent >= 20000) & (low < 6)


def evaluate(history, idx, center, var, market, move):
    samples = history[2 : DAY - HOUR : 3, idx, 3]
    changes = np.log(samples[1:] / samples[:-1])
    beta = min(2.0, math.fsum(center * (changes - math.fsum(changes) / 91)) / var)
    resid = changes - center * beta
    resid -= math.fsum(resid) / 91
    noise = 2 * math.sqrt(math.fsum(resid * resid) / 91)
    gap = beta * market - move
    return beta, noise, gap, gap - max(noise, FRICTION)


class Selection:
    def __init__(self, names):
        require(tuple(sorted(set(names))) == names, "unordered market")
        self.names = names
        self.b = names.index(BTC) if BTC in names else -1
        self.last = {k: {} for k in KINDS}

    def choose(self, t, offset, history, eligible):
        require(
            0 <= offset < DAY
            and history.shape == (DAY, len(self.names), 6)
            and eligible.shape == (len(self.names),),
            "future or missing bars",
        )
        b = self.b
        btc_ok = b >= 0 and bool(eligible[b])
        use = eligible.copy()
        if b >= 0:
            use[b] = False
        n = int(np.sum(use))
        cut = {
            "tick": t,
            "liquid": n,
            "btc_ok": int(btc_ok),
            "wide": 0,
            **dict.fromkeys(KINDS, 0),
            "universe": np.packbits(use, bitorder="little").tobytes().hex(),
        }
        rows = []
        if n < 10 or not btc_ok:
            return cut, rows
        close = history[:, :, 3]
        btc = float(np.log(close[-1, b] / close[-1 - HOUR, b]))
        if btc <= 0:
            return cut, rows
        ids = np.flatnonzero(use)
        one = np.log(close[-1, ids] / close[-1 - HOUR, ids])
        if np.median(one) <= 0:
            return cut, rows
        cut["wide"] = 1
        if offset > 22 * HOUR or 2 * btc <= FRICTION:
            return cut, rows
        # The clipped slope is at most 2. A nonnegative move larger
        # than this bound cannot meet even the round trip cost.
        possible = np.flatnonzero((one >= 0) & (one <= 2 * btc - FRICTION + 1e-13))
        if not len(possible):
            return cut, rows
        train = close[2 : DAY - HOUR : 3, b]
        ret = np.log(train[1:] / train[:-1])
        if ret.min() == ret.max():
            return cut, rows
        center = ret - math.fsum(ret) / 91
        var = math.fsum(center * center)
        if var <= 0:
            return cut, rows
        quick = float(np.log(close[-1, b] / close[-4, b]))
        details = {}

        def data(j):
            if j not in details:
                i = int(ids[j])
                slope, noise, gap, score = evaluate(
                    history, i, center, var, btc, float(one[j])
                )
                details[j] = {
                    "beta": slope,
                    "btc": btc,
                    "move": float(one[j]),
                    "fast": float(np.log(close[-1, i] / close[-4, i])),
                    "noise": noise,
                    "gap": gap,
                    "score": score,
                }
            return details[j]

        candidates = []
        for j in possible.tolist():
            result = data(j)
            if result["beta"] > 0 and result["score"] > 0:
                candidates.append(j)
        candidates.sort(key=lambda j: (-details[j]["score"], self.names[ids[j]]))
        if not candidates:
            return cut, rows
        liquidity = {}
        for key in KINDS:
            quota = cut["lag"] if key == "leader" else 2
            if quota == 0:
                continue
            order = (
                np.argsort(-one, kind="stable").tolist()
                if key == "leader"
                else candidates
            )
            for j in order:
                i = int(ids[j])
                if t - self.last[key].get(i, t - HOUR) < HOUR:
                    continue
                r = data(j)
                if key == "lag" and r["fast"] <= max(0.0, r["beta"] * quick):
                    continue
                if i not in liquidity:
                    vol = history[:, i, 5]
                    hour = math.fsum(vol[-HOUR:])
                    floor = quartile(vol)
                    require(
                        hour >= 20000 and floor >= 1000 and math.fsum(vol) >= 500000,
                        "liquidity boundary",
                    )
                    liquidity[i] = (hour, floor)
                hour, floor = liquidity[i]
                cut[key] += 1
                self.last[key][i] = t
                rows.append(
                    {
                        "tick": t,
                        "kind": key,
                        "rank": cut[key],
                        "symbol": self.names[i],
                        "reference": float(close[-1, i]),
                        "hour": hour,
                        "quartile": floor,
                        **r,
                    }
                )
                if cut[key] == quota:
                    break
        return cut, rows


def scan(start, x, engine):
    allowed = masks(x)
    for j in range(DAY):
        yield engine.choose(start + j, j, x[j : j + DAY], allowed[j])

"""Cross-sectional comparisons and absolute cash forecasts trained only on completed weeks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research_experts_data import CLOSE, HIGH, LOW, WARM, Market, Q
from research_pairwise_data import PERIOD, WEEK

MODES = (
    "primary",
    "always",
    "absolute",
    "momentum",
    "laggards",
    "two",
    "frozen",
    "carry",
)
VIEW = 32
CONTROLS = 99
RIDGE = 2.0
MINIMUM = 0.0035


def ranks(x: np.ndarray) -> np.ndarray:
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid feature vector")
    if len(x) < 2:
        return np.zeros(len(x))
    _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
    mid = 2 * np.cumsum(count) - count - 1
    return mid[inverse] / (len(x) - 1) - 1


@dataclass(frozen=True)
class View:
    stamp: int
    assets: np.ndarray
    x: np.ndarray
    liquidity: np.ndarray
    move: np.ndarray

    def __post_init__(self):
        n = len(self.assets)
        if (
            self.assets.shape != (n,)
            or self.assets.dtype.kind not in "iu"
            or np.any(self.assets < 0)
            or (n > 1 and np.any(self.assets[1:] <= self.assets[:-1]))
            or self.x.shape != (n, VIEW)
            or self.liquidity.shape != (n,)
            or self.move.shape != (n,)
            or any(
                not np.isfinite(z).all() for z in (self.x, self.liquidity, self.move)
            )
            or np.any(self.liquidity <= 0)
            or np.any(np.abs(self.x) > 1.0)
        ):
            raise ValueError("Invalid dated predictors")
        for z in (self.assets, self.x, self.liquidity, self.move):
            z.flags.writeable = False


def features(p: Market, w: int) -> View:
    if not 0 <= w < p.days // 7:
        raise ValueError("Invalid week")
    t = WARM + w * 7
    stamp = p.first + w * WEEK
    z = p.x[t - 57 : t]
    px = z[:, :, CLOSE]
    turnover = z[:, :, Q]
    liquidity = np.median(turnover[-28:], axis=0)
    eligible = (
        np.isfinite(px).all(0) & (turnover[-1] >= 500000) & (liquidity >= 2000000)
    )
    btc = p.names.index("BTC")
    ids = np.flatnonzero(eligible)
    if not len(ids) or not np.isfinite(px[:, btc]).all():
        return View(
            stamp,
            np.array([], dtype=int),
            np.zeros((0, VIEW)),
            np.zeros(0),
            np.zeros(0),
        )
    x = px[:, ids]
    r = np.diff(np.log(x), axis=0)
    v = turnover[:, ids]
    market = px[:, btc]
    b = np.diff(np.log(market))
    risk = r[-28:].std(0)
    beta = ((r - r.mean(0)) * (b - b.mean())[:, None]).mean(0) / max(b.var(), 1.0e-6)
    beta[ids == btc] = 1.0
    drift = np.log(x[-1] / x[-29])
    change = np.log(x[-1] / x[-8])
    interval = np.log(z[:, ids, HIGH] / z[:, ids, LOW])
    high = z[-28:, ids, HIGH].max(0)
    low = z[-28:, ids, LOW].min(0)
    unit = (x[-1] - low) / np.maximum(high - low, 1.0e-12)
    med = liquidity[ids]
    burst = np.log(v[-3:].mean(0) / med)
    weighted = (r[-28:] * v[-28:]).sum(0) / v[-28:].sum(0)
    rel = change - beta * np.log(market[-1] / market[-8])
    terms = (
        r[-1],
        change,
        drift,
        np.log(x[-1] / x[-57]),
        risk,
        r[-28:].min(0),
        unit,
        interval[-28:-7].mean(0) - interval[-7:].mean(0),
        (r[-28:] > 0).mean(0),
        med,
        burst,
        weighted,
        rel,
        beta,
    )
    ordered = np.stack([ranks(a) for a in terms], axis=1)
    regime = np.tanh(np.log(market[-1] / market[-29]) / 0.1)
    common = np.array(
        [1.0, regime, 2 * (change > 0).mean() - 1.0, np.tanh(b[-28:].std() / 0.03)]
    )
    predictors = np.hstack((np.tile(common, (len(ids), 1)), ordered, ordered * regime))
    return View(stamp, ids, predictors, med, drift)


def shuffle(v: View, controls: int) -> np.ndarray:
    if not 0 <= controls <= CONTROLS:
        raise ValueError("Invalid control count")
    rng = np.random.default_rng(576937 + v.stamp // WEEK)
    table = np.tile(np.arange(len(v.x)), (controls + 1, 1))
    if controls:
        for group in np.array_split(np.argsort(v.liquidity, kind="stable"), 4):
            if len(group) > 1:
                table[1:, group] = group[
                    np.argsort(rng.random((controls, len(group))), axis=1)
                ]
    return table


@dataclass(frozen=True)
class Fact:
    stamp: int
    n: int
    pairs: int
    gram: np.ndarray
    rhs: np.ndarray

    def __post_init__(self):
        if (
            self.pairs != self.n * (self.n - 1) // 2
            or self.n < 0
            or self.gram.shape != (2, VIEW, VIEW)
            or self.rhs.ndim != 3
            or self.rhs.shape[:2] != (2, VIEW)
            or not 1 <= self.rhs.shape[-1] <= CONTROLS + 1
            or not np.isfinite(self.gram).all()
            or not np.isfinite(self.rhs).all()
        ):
            raise ValueError("Invalid weekly statistics")
        self.gram.flags.writeable = False
        self.rhs.flags.writeable = False


def observe(v: View, y: np.ndarray, controls: int) -> Fact:
    """Compress all unordered pair differences exactly, keeping one total weight per week."""
    x = v.x
    n = len(x)
    if (
        y.shape != (n,)
        or not np.isfinite(y).all()
        or np.any(y > 0.25)
        or np.any(y < -1.0)
    ):
        raise ValueError("Unregistered returns")
    permutations = shuffle(v, controls)
    m = n * (n - 1) // 2
    g = np.zeros((2, VIEW, VIEW))
    b = np.zeros((2, VIEW, controls + 1))
    if n:
        raw = x.T @ x
        g[1] = raw / n
        b[1] = (x.T @ y[permutations].T) / n
        if m:
            sums = x.sum(0)
            g[0] = (n * raw - np.outer(sums, sums)) / m
            gap = y[:, None] - y[None, :]
            pay = (np.sign(gap) * np.sqrt(np.abs(gap))).sum(1)
            b[0] = (x.T @ pay[permutations].T) / m
    return Fact(v.stamp, n, m, g, b)


def fit(history: list[Fact], stamp: int) -> np.ndarray:
    if len(history) != PERIOD or any(
        r.stamp != stamp - (PERIOD - j) * WEEK or r.rhs.shape != history[0].rhs.shape
        for j, r in enumerate(history)
    ):
        raise ValueError("Need exactly the previous 104 calendar weeks")
    gram = np.sum([r.gram for r in history], axis=0) + RIDGE * np.eye(VIEW)
    rhs = np.sum([r.rhs for r in history], axis=0)
    return np.linalg.solve(gram, rhs)


def choose(v: View, rank: np.ndarray, net: np.ndarray, mode: str) -> np.ndarray:
    if (
        mode not in MODES
        or net.shape != v.move.shape
        or rank.shape != v.move.shape
        or not np.isfinite(rank).all()
        or not np.isfinite(net).all()
    ):
        raise ValueError("Unknown selector or quotes")
    quality = {"momentum": v.move, "laggards": -v.move, "absolute": net}.get(mode, rank)
    ok = (
        np.arange(len(net))
        if mode in ("momentum", "laggards", "always")
        else np.flatnonzero(net > MINIMUM)
    )
    order = ok[np.argsort(-quality[ok], kind="stable")]
    return order[: 2 if mode == "two" else 4]

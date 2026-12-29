"""V18 price forecasts and direct net payoff, calibrated after ranking.

Only past settled examples and current context enter this module. A
forecast at a block boundary never receives the block being predicted.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, replace

import numpy as np

from research_launch_day_features import FIELDS, Context
from research_launch_day_source import DAY, STEP, WARM
from research_launch_day_trade import BASE, HEAVY, Route, Settlement
from research_launch_model import SETTINGS

POLICIES = ("adjusted", "raw", "active", "stress")
SLOTS = DAY // STEP
UPDATE = 7 * SLOTS
PRIOR = 48.0


@dataclass(frozen=True)
class Example:
    tick: int
    x: np.ndarray
    offer: np.ndarray
    net: np.ndarray
    filled: np.ndarray
    price: np.ndarray


@dataclass(frozen=True)
class Forecast:
    raw: np.ndarray
    net: np.ndarray
    fill: np.ndarray
    initial_win: np.ndarray
    win: np.ndarray
    up: np.ndarray
    bands: np.ndarray


def predictors(c: Context, offer):
    if offer.shape != c.prices.shape or not np.all(np.isfinite(offer) & (offer > 0)):
        raise ValueError("invalid currently affordable sizes")
    return np.column_stack((c.features, np.log1p(offer), offer * 1000 / c.turnover))


def training(p: Context, path: Route, out: Settlement):
    """Only called after the last possible execution in this closed block."""
    if (
        path.costs != BASE
        or not np.array_equal(p.prices, path.reference)
        or len(p.ids) != len(out.net)
        or (out.net[~out.filled] != 0).any()
    ):
        raise ValueError("mismatched history")
    return Example(
        p.tick,
        predictors(p, out.reserve),
        out.reserve,
        out.net,
        out.filled,
        path.price_return,
    )


def split(t: int, history):
    """56 train days, one gap, 14 calibration days and a second gap."""
    h = list(history)
    if (
        (t + 36) % DAY
        or len(h) != WARM * SLOTS
        or any(row.tick != t - (len(h) - k) * STEP for k, row in enumerate(h))
    ):
        raise ValueError("wrong calendar, cutoff or history length")
    return h[: 56 * SLOTS], h[57 * SLOTS : -SLOTS]


def order(net, offer):
    if (
        net.shape != offer.shape
        or not np.isfinite(net).all()
        or not np.all(np.isfinite(offer) & (offer > 0))
    ):
        raise ValueError("invalid prospective rank")
    return np.argsort(-(net * offer), kind="stable")


def cells(net, offer):
    """Best three, next thirteen, rest. Separate signs before adjustment."""
    rank = order(net, offer)
    cell = np.full(len(rank), 2, dtype=np.int8)
    cell[rank[:16]] = 1
    cell[rank[:3]] = 0
    return cell + 3 * (net > 0).astype(np.int8)


def corrections(examples, forecasts):
    sums = np.zeros((6, 4))
    for e, f in zip(examples, forecasts, strict=True):
        ci = cells(f.raw, e.offer)
        delta = np.minimum(e.net, 0.10) - f.raw
        w = (e.net > 0).astype(float) - f.initial_win
        data = np.column_stack((delta, np.ones(len(ci)), w * e.filled, e.filled))
        np.add.at(sums, ci, data)
    return sums[:, [0, 2]] / (sums[:, [1, 3]] + PRIOR)


def correct(f: Forecast, offer, a):
    correction = a[cells(f.raw, offer)]
    return replace(
        f,
        net=np.clip(f.raw + correction[:, 0], -1, 0.1),
        win=np.clip(f.initial_win + correction[:, 1], 0.0, 1.0),
    )


def _learn(x, y, weights, objective, alpha=None):
    if len(y) == 0:
        raise ValueError("no examples for a forecast head")
    if np.all(y == y[0]):
        return float(y[0])
    gbm = importlib.import_module("lightgbm")
    if gbm.__version__ != "4.6.0":
        raise RuntimeError("the frozen model requires LightGBM 4.6.0")
    params = {**SETTINGS, "objective": objective}
    if alpha is not None:
        params["alpha"] = alpha
    data = gbm.Dataset(
        np.ascontiguousarray(x),
        label=y.astype(float),
        weight=weights / weights.mean(),
        params=params,
    )
    return gbm.train(params, data, num_boost_round=60)


def _scores(heads, x):
    if not len(x):
        return np.empty((0, 7))
    result = np.column_stack(
        [
            np.full(len(x), h) if isinstance(h, float) else h.predict(x, num_threads=2)
            for h in heads
        ]
    )
    if result.shape != (len(x), 7) or not np.isfinite(result).all():
        raise ValueError("invalid forecast")
    return result


def forecast(mat):
    net = np.clip(mat[:, 0], -1, 0.10)
    fill, positive, up = np.clip(mat[:, 1:4], 0, 1).T
    return Forecast(
        net, net, fill, positive, positive, up, np.sort(mat[:, 4:7], axis=1)
    )


@dataclass(frozen=True)
class Model:
    start: int
    heads: list
    adjust: np.ndarray
    counts: dict

    def predict(self, p: Context, offer):
        if not self.start <= p.tick < self.start + UPDATE * STEP:
            raise ValueError("outside seven-day forecast window")
        f = forecast(_scores(self.heads, predictors(p, offer)))
        return correct(f, offer, self.adjust)


def fit(t: int, history):
    train, cal = split(t, history)
    if any(
        row.x.shape != (len(row.net), len(FIELDS) + 2)
        or row.filled.dtype.kind != "b"
        or not (np.isfinite(row.x).all() and np.isfinite(row.net).all())
        or (row.net[~row.filled] != 0).any()
        or (row.net < -1 - 1e-12).any()
        for row in train + cal
    ):
        raise ValueError("invalid settled examples")
    x, net, filled, price = (
        np.concatenate([getattr(r, name) for r in train])
        for name in ("x", "net", "filled", "price")
    )
    if not len(x) or not filled.any():
        raise ValueError("not enough prior observations")
    weights = np.concatenate(
        [np.full(len(r.net), 1 / max(1, len(r.net))) for r in train]
    )
    current = np.isfinite(price)
    targets = np.minimum(net, 0.10)
    heads = [
        _learn(x, targets, weights, "regression"),
        _learn(x, filled, weights, "binary"),
        _learn(x[filled], net[filled] > 0, weights[filled], "binary"),
        _learn(x[current], price[current] > 0, weights[current], "binary"),
        *[
            _learn(x[current], price[current], weights[current], "quantile", a)
            for a in (0.1, 0.5, 0.9)
        ],
    ]
    scores = _scores(heads, np.concatenate([r.x for r in cal]))
    edges = np.cumsum([len(e.net) for e in cal])
    a = corrections(cal, [forecast(part) for part in np.split(scores, edges[:-1])])
    return Model(
        t,
        heads,
        a,
        {
            "first_train": train[0].tick,
            "last_train": train[-1].tick,
            "first_validation": cal[0].tick,
            "last_validation": cal[-1].tick,
            "trained": len(x),
            "executions": int(filled.sum()),
            "known_prices": int(current.sum()),
            "calibrated": len(scores),
        },
    )


def decide(p: Context, f: Forecast, capital: dict[str, float]):
    if set(capital) != set(POLICIES):
        raise ValueError("incomplete book set")
    offer = p.offers(capital["adjusted"])
    ranked = order(f.raw, offer)
    adjusted = order(f.net, offer)

    def pick(k, ids, positive=None):
        available = capital[k] * 0.90
        budget = p.offers(capital[k])
        min_size = HEAVY.minimum if k == "stress" else BASE.minimum
        selected = []
        for j in ids:
            if positive is not None and positive[j] <= 0:
                break
            if not min_size <= budget[j] <= available + 1e-9:
                continue
            selected.append(int(j))
            available -= budget[j]
            if len(selected) == 16:
                break
        return np.array(selected, dtype=np.int32)

    main = pick("adjusted", adjusted, f.net)
    return {
        "adjusted": main,
        "raw": pick("raw", ranked, f.raw),
        "active": pick("active", ranked[:3]),
        "stress": pick("stress", main),
    }

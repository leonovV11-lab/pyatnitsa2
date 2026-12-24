"""Calibrated, per-instrument conditional return distributions. No broker or live market imports."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, fields

import numpy as np

from research_experts_data import MARK, Q
from research_forecast_data import (
    LOOKBACK,
    WEEK,
    Panel,
    past,
    realized,
    training_bounds,
)

# One specification across symbols. No validation-time choice between models.
COMMON_RIDGE = 5.0
LOCAL_RIDGE = 52.0
PRIOR = 26.0
GRID = 257
FACTOR = (1 - 0.0015) * (1 - 0.002) / ((1 + 0.0015) * (1 + 0.002))
MIN_LABELS = 26
HURDLE = 0.55


def leverage(symbol: str) -> bool:
    return symbol not in {"JUP", "SYRUP"} and symbol.endswith(
        ("UP", "DOWN", "BEAR", "BULL")
    )


@dataclass(frozen=True)
class Features:
    x: np.ndarray
    scale: np.ndarray
    observed: np.ndarray
    complete: np.ndarray
    liquidity: np.ndarray
    volume: np.ndarray
    close: np.ndarray


def condition(tape: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """Market context from spot returns known before the Monday decision."""
    if tape.shape != (LOOKBACK, len(names), 9):
        raise ValueError("Expected 29 completed days")
    prices = tape[:, :, MARK]
    with np.errstate(invalid="ignore"):
        moves = np.log(prices[-1] / prices[-8])
    momentum = moves[np.isfinite(moves)]
    width = 2 * float(np.mean(momentum > 0)) - 1 if len(momentum) else 0.0
    scatter = (
        float(np.median(np.abs(momentum - np.median(momentum))))
        if len(momentum)
        else 0.0
    )
    b = prices[:, names.index("BTC")]
    known = bool(np.isfinite(b).all())
    return np.array(
        [
            math.tanh(math.log(b[-1] / b[-8]) / 0.08) if known else 0.0,
            math.tanh(math.log(b[-1] / b[0]) / 0.16) if known else 0.0,
            width,
            math.tanh(scatter / 0.08),
            float(known),
        ]
    )


def features(tape: np.ndarray, market: np.ndarray) -> Features:
    if (
        tape.ndim != 3
        or tape.shape[0] != LOOKBACK
        or tape.shape[2] != 9
        or market.shape != (5,)
        or not np.isfinite(market).all()
    ):
        raise ValueError("Invalid history or market context")
    # Contiguous per-asset reductions prevent task boundaries changing floating point sums.
    close = np.ascontiguousarray(tape[:, :, MARK].T)
    q = np.ascontiguousarray(tape[1:, :, Q].T)
    observed = np.isfinite(close[:, -1])
    complete = np.isfinite(close).all(1) & np.isfinite(q).all(1) & (market[-1] == 1.0)
    mid = np.where(complete[:, None], close, 1.0)
    vol = np.where(complete[:, None], q, 1.0)
    d = np.diff(np.log(mid), axis=1)
    sig = np.clip(d.std(1) * np.sqrt(6), 0.005, 0.60)
    week = np.tanh(d[:, -7:].sum(1) / sig)
    trend = np.tanh(d.sum(1) / (2 * sig))
    flow = np.tanh(np.log(vol[:, -7:].mean(1) / vol[:, :-7].mean(1)))
    downside = (d < 0).mean(1) * 2 - 1
    risk = np.tanh(np.log(sig / 0.07))
    matrix = np.column_stack(
        (
            np.ones(len(sig)),
            week,
            trend,
            flow,
            downside,
            risk,
            np.broadcast_to(market[:4], (len(sig), 4)),
            week - market[0],
            week * market[2],
            trend * market[1],
            flow * week,
        )
    )
    matrix[~complete] = 0
    return Features(
        matrix, sig, observed, complete, np.median(vol, axis=1), q[:, -1], close[:, -1]
    )


@dataclass(frozen=True)
class Model:
    names: tuple[str, ...]
    first: int
    pooled: np.ndarray
    local: np.ndarray
    counts: np.ndarray
    own: np.ndarray
    prior: np.ndarray
    naive: np.ndarray
    support: tuple[int, int, int, int]

    def digest(self) -> str:
        h = hashlib.sha256()
        for f in fields(self):
            v = getattr(self, f.name)
            h.update(f.name.encode())
            if isinstance(v, np.ndarray):
                h.update(str((v.shape, str(v.dtype))).encode())
                h.update(v.tobytes())
            else:
                h.update(repr(v).encode("utf8"))
        return h.hexdigest()


def _sample(p: Panel, start: int, stop: int):
    xs = []
    scales = []
    raw = []
    for stamp in range(start, stop, WEEK):
        tape = past(p, stamp)
        f = features(tape, condition(tape, p.names))
        returns = realized(p, stamp)
        xs.append(f.x)
        scales.append(f.scale)
        raw.append(np.where(f.complete & np.isfinite(returns), returns, np.nan))
    x = np.stack(xs)
    returns = np.stack(raw)
    normal = np.log1p(returns) / np.stack(scales)
    valid = np.isfinite(normal)
    return x, returns, normal, valid


def _empirical(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Each calendar week contributes equal mass, even as the market grows."""
    data = values[mask]
    if not len(data):
        raise ValueError("No historical evidence")
    count = mask.sum(1)
    weights = np.repeat(1 / np.maximum(count, 1), count)
    order = np.argsort(data, kind="stable")
    grid = (np.arange(GRID) + 0.5) / GRID
    cumulative = np.cumsum(weights[order])
    return data[order[np.searchsorted(cumulative, grid * cumulative[-1])]]


def fit(p: Panel, first: int) -> Model:
    """Train a pooled model and shrink each asset's slopes toward the market estimate."""
    a, b, c, d = training_bounds(first)
    if p.venue != "binance" or p.first > a or first > p.first + p.days * 86400:
        raise ValueError("Incomplete reference tape")
    x, _, y, mask = _sample(p, a, b)
    if (mask.sum(1) > 0).sum() < 52:
        raise ValueError("Insufficient fitting weeks")
    weights = mask / np.maximum(1, mask.sum(1, keepdims=True))
    clean = np.where(mask, np.clip(y, -4, 4), 0.0)
    k = x.shape[-1]
    eye = np.eye(k)
    xx = x.reshape(-1, k)
    gram = xx.T @ (xx * weights.reshape(-1, 1))
    rhs = xx.T @ (clean * weights).ravel()
    pooled = np.linalg.solve(gram + COMMON_RIDGE * eye, rhs)
    local = np.tile(pooled, (len(p.names), 1))
    counts = mask.sum(0)
    for i in np.flatnonzero(counts):
        u = x[mask[:, i], i]
        v = clean[mask[:, i], i]
        local[i] = np.linalg.solve(
            u.T @ u + LOCAL_RIDGE * eye, u.T @ v + LOCAL_RIDGE * pooled
        )
    z, raw, scaled, ok = _sample(p, c, d)
    if (ok.sum(1) > 0).sum() < 26:
        raise ValueError("Insufficient calibration weeks")
    residual = scaled - np.sum(z * local[None, :, :], axis=-1)
    return Model(
        p.names,
        first,
        pooled,
        local,
        counts,
        np.ascontiguousarray(residual.T),
        _empirical(residual, ok),
        _empirical(raw, ok),
        (int(mask.sum()), int(ok.sum()), int(mask.any(1).sum()), int(ok.any(1).sum())),
    )


def finite(x: float):
    return float(x) if math.isfinite(x) else None


def _quantiles(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    order = np.argsort(y, axis=1, kind="stable")
    vals = np.take_along_axis(y, order, axis=1)
    cum = np.take_along_axis(w, order, axis=1).cumsum(1)
    return np.column_stack(
        [
            vals[np.arange(len(y)), np.argmax(cum >= q * cum[:, -1, None], axis=1)]
            for q in (0.1, 0.5, 0.9)
        ]
    )


def predict(model: Model, names: tuple[str, ...], a: Features) -> list[dict]:
    """Each row uses its own history and a common prior, independent of neighbours in a task."""
    ids = {s: i for i, s in enumerate(model.names)}
    n = len(names)
    if n != len(a.x) or not n:
        raise ValueError("Inconsistent asset rows")
    where = np.array([ids.get(s, -1) for s in names])
    known = where >= 0
    coef = np.where(known[:, None], model.local[where], model.pooled)
    count = np.where(known, model.counts[where], 0)
    own = np.where(known[:, None], model.own[where], np.nan)
    valid = np.isfinite(own)
    shift = (a.x * coef).sum(1)
    err = np.concatenate(
        [np.broadcast_to(model.prior, (n, GRID)), np.nan_to_num(own)], axis=1
    )
    mass = np.concatenate(
        [np.full((n, GRID), PRIOR / GRID), valid.astype(float)], axis=1
    )
    # Distribution of changes at executable times. No outcome of the current week is used.
    y = np.expm1(np.clip(a.scale[:, None] * (shift[:, None] + err), -30, 30))
    y[~a.complete, :GRID] = model.naive
    mass[~a.complete, GRID:] = 0
    mass /= mass.sum(1, keepdims=True)
    net = (1 + y) * FACTOR - 1
    p_up = np.clip((mass * (y > 0)).sum(1), 0, 1)
    p_down = np.clip((mass * (y < 0)).sum(1), 0, 1)
    p_flat = np.clip((mass * (y == 0)).sum(1), 0, 1)
    p_net = np.clip((mass * (net > 0)).sum(1), 0, 1)
    mean = (mass * np.clip(net, -0.30, 0.30)).sum(1)
    bands = _quantiles(y, mass)
    estimates = []
    for i, name in enumerate(names):
        status = (
            "no_quote"
            if not a.observed[i]
            else "cold"
            if not a.complete[i]
            else "pooled"
            if not count[i]
            else "local"
        )

        def val(z, idx=i):
            return float(z[idx]) if a.observed[idx] else None

        reason = next(
            (
                why
                for test, why in (
                    (not a.complete[i], status),
                    (leverage(name), "leveraged"),
                    (count[i] < MIN_LABELS, "history"),
                    (a.volume[i] < 500_000 or a.liquidity[i] < 2_000_000, "liquidity"),
                    (p_net[i] < HURDLE, "probability"),
                    (mean[i] <= 0, "expectation"),
                )
                if test
            ),
            "candidate",
        )
        side = ("up", "down", "flat")[int(np.argmax([p_up[i], p_down[i], p_flat[i]]))]
        estimates.append(
            {
                "symbol": name,
                "status": status,
                "close": finite(a.close[i]),
                "train_count": int(count[i]),
                "cal_count": int(valid[i].sum()),
                "volume": finite(a.volume[i]),
                "volume28": float(a.liquidity[i]) if a.complete[i] else None,
                "volatility": float(a.scale[i]) if a.complete[i] else None,
                "p_up": val(p_up),
                "p_down": val(p_down),
                "p_flat": val(p_flat),
                "p_net": val(p_net),
                "direction": side if a.observed[i] else None,
                "low": val(bands[:, 0]),
                "median": val(bands[:, 1]),
                "high": val(bands[:, 2]),
                "mean_net": val(mean),
                "rank": float(mean[i] / max(0.01, -bands[i, 0]))
                if reason == "candidate"
                else None,
                "eligible": reason == "candidate",
                "reason": reason,
            }
        )
    return estimates

"""Lagged fund demand, equal risk contributions, and a rolling drawdown overlay."""

from __future__ import annotations

import math

import numpy as np

from research_experts_data import CLOSE, WARM, Market, Q
from research_flows_data import WEEK, Flow, aligned

MODES = (
    "primary",
    "plain",
    "constant",
    "reverse",
    "late",
    "unbraked",
    "equal",
    "unscaled",
    "majors",
)
VOL = 0.06
LIMIT = 0.35
TRAIL = 63
DAYS = 84


def equal_risk(cov: np.ndarray) -> np.ndarray:
    """Positive risk budgets by cyclic exact minimization of 0.5 x' C x - sum(log(x))."""
    if (
        cov.ndim != 2
        or len(cov) == 0
        or len(cov) > 8
        or cov.shape[0] != cov.shape[1]
        or not np.isfinite(cov).all()
        or not np.allclose(cov, cov.T, rtol=1.0e-12, atol=1.0e-15)
    ):
        raise ValueError("Invalid covariance")
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as e:
        raise ValueError("Positive definite covariance required") from e
    x = 1 / np.sqrt(np.diag(cov))
    for _ in range(512):
        for i in range(len(x)):
            a = cov[i, i]
            b = cov[i] @ x - a * x[i]
            z = math.hypot(float(b), 2 * math.sqrt(a))
            x[i] = 2 / (z + b) if b >= 0 else (z - b) / (2 * a)
        if np.max(np.abs(x * (cov @ x) - 1)) <= 1.0e-11:
            return x / x.sum()
    raise ArithmeticError("Risk allocation did not converge")


def brake(history: list[float]) -> float:
    """Scale after losses using only the actual equity path of this account."""
    trail = history[-TRAIL:]
    if not trail or min(trail) < 0 or not all(map(math.isfinite, trail)):
        raise ValueError("Invalid equity history")
    peak = max(trail)
    if 5 * trail[-1] <= 4 * peak:
        return 0.0
    if 25 * trail[-1] >= 23 * peak:
        return 1.0
    draw = 1 - trail[-1] / peak
    return min(1.0, max(0.0, (0.2 - draw) / 0.12))


def exposure(a: np.ndarray, mode: str) -> float:
    if mode not in MODES or a.shape != (2,) or np.any(np.abs(a) > 1):
        raise ValueError("Unknown rule or invalid demand index")
    if mode in ("plain", "majors"):
        return 1.0
    if mode == "constant":
        return 0.5
    if not np.isfinite(a).all():
        return 0.0
    score = float(a.mean())
    return min(1.0, max(0.0, 0.5 + (-score if mode == "reverse" else score)))


def order(
    p: Market, v: Flow, w: int, history: list[float], mode: str
) -> tuple[np.ndarray, dict]:
    if not 0 <= w < p.days // 7 or mode not in MODES:
        raise ValueError("Outside registered rules or weeks")
    stamp = p.first + w * WEEK
    indices, dates = aligned(v, stamp, 7 if mode == "late" else 0)
    factor = exposure(indices, mode)
    scale = 1.0 if mode in ("unbraked", "majors") else brake(history)
    t = WARM + w * 7
    z = p.x[t - DAYS - 1 : t]
    target = np.zeros(len(p.names))
    vol = None
    if mode == "majors":
        for name in ("BTC", "ETH"):
            target[p.names.index(name)] = 0.5
    else:
        px = z[:, :, CLOSE]
        ok = (
            np.isfinite(px).all(0)
            & (z[-1, :, Q] >= 100000)
            & (np.median(z[-28:, :, Q], axis=0) >= 500000)
        )
        r = np.diff(np.log(px), axis=0)
        short = np.log(px[-1] / px[-29])
        ids = np.flatnonzero(ok & (px[-1] > px[-29]) & (px[-1] > px[-57]))
        vol = 0.0
        if len(ids):
            score = short[ids] / np.maximum(1.0e-10, r[-28:, ids].std(axis=0))
            use = ids[np.argsort(-score, kind="stable")[:8]]
            x = r[:, use]
            residual = x - x.mean(0)
            raw = residual.T @ residual / (DAYS - 1)
            cov = 0.75 * raw + 0.25 * np.diag(np.diag(raw)) + np.eye(len(use)) * 1.0e-6
            weights = (
                np.full(len(use), 1 / len(use)) if mode == "equal" else equal_risk(cov)
            )
            weights = np.minimum(LIMIT, weights)
            size = math.sqrt(float(7 * (weights @ cov @ weights)))
            if mode != "unscaled" and size > VOL:
                weights *= VOL / size
            target[use] = weights * factor * scale
            if 1.0 < target.sum() <= 1.0 + 1.0e-12:
                target *= 1.0 - 2.0e-12
            vol = math.sqrt(float(7 * (target[use] @ cov @ target[use])))
    if (
        target.sum() > 1.0 + 1.0e-12
        or not np.isfinite(target).all()
        or np.any(target < 0)
        or (target > 0.5).any()
    ):
        raise ValueError("Invalid budget")
    return target, {
        "stamp": stamp,
        "known": dates.tolist(),
        "flows": [float(q) if np.isfinite(q) else None for q in indices],
        "multiplier": factor,
        "brake": scale,
        "vol": vol,
        "desired": {p.names[int(i)]: float(target[i]) for i in np.flatnonzero(target)},
    }

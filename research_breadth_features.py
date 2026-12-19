"""One graph per Monday. Compare a coin with its previous neighbours and observable buy flow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research_breadth_data import BUY, HISTORY, WEEK, C, Frame, H, L, Q, reserved

PEERS = 5
CELLS = 64
FEATURES = (
    "bias",
    "peer_gap",
    "peer_move",
    "market_gap",
    "last_move",
    "fresh_flow",
    "flow",
    "turnover",
    "close_location",
    "commonality",
    "volatility",
    "momentum",
    "market_move",
    "breadth",
    "dispersion",
    "skew",
    "btc",
    "gap_flow",
    "gap_common",
    "gap_trend",
    "gap_dispersion",
    "breakaway",
    "turn_flow",
    "volume_gap",
    "relative_buy",
)
INDEX = {k: i for i, k in enumerate(FEATURES)}


@dataclass(frozen=True)
class Graph:
    ids: np.ndarray
    near: np.ndarray
    sigma: np.ndarray
    affinity: np.ndarray


@dataclass(frozen=True)
class Context:
    valid: np.ndarray
    x: np.ndarray
    cell: np.ndarray
    regimes: tuple[bool, bool]


def mean(x: np.ndarray, axis: int) -> np.ndarray:
    return np.nansum(x, axis=axis) / np.maximum(1, np.isfinite(x).sum(axis=axis))


def _unit(values: np.ndarray) -> np.ndarray:
    centered = np.nan_to_num(values - mean(values, 0))
    return centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-10)


def neighbours(p: Frame, w: int, core: bool) -> Graph:
    if not 0 <= w < p.weeks:
        raise ValueError("Invalid week")
    end = HISTORY + w * WEEK - 12
    change = np.diff(np.log(p.x[end - 113 : end, :, C]), axis=0)
    mask = np.array([not core or not reserved(k) for k in p.names])
    vol = np.sqrt(mean((change - mean(change, 0)) ** 2, 0))
    ids = np.flatnonzero(mask & (np.isfinite(change).sum(axis=0) >= 106) & (vol >= 0.002) & (vol <= 0.15))
    if len(ids) < PEERS + 1:
        return Graph(np.empty(0, dtype=int), np.zeros((0, PEERS), int), np.empty(0), np.empty(0))
    data = np.clip(change[:, ids], -0.18, 0.18)
    raw = _unit(data)
    residual = _unit(data - mean(data, 1)[:, None])
    affinity = 0.6 * (raw.T @ raw) + 0.4 * (residual.T @ residual)
    np.fill_diagonal(affinity, -np.inf)
    near = np.argsort(-affinity, axis=1, kind="stable")[:, :PEERS]
    strength = np.take_along_axis(affinity, near, axis=1).mean(axis=1)
    return Graph(ids, near, vol[ids], strength)


def _windows(data: np.ndarray, tick: np.ndarray, n: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(data, n, axis=0)[tick - n]


def context(p: Frame, w: int, core: bool) -> Context:
    """The completed six-hour block immediately preceding a tick is the latest input."""
    graph = neighbours(p, w, core)
    ids = graph.ids
    index = HISTORY + w * WEEK
    valid = np.zeros((WEEK, len(p.names)), dtype=bool)
    features = np.zeros((*valid.shape, len(FEATURES)))
    cell = np.zeros_like(valid, dtype=np.uint8)
    btc = bool(p.x[index - 1, 0, C] > p.x[index - 29, 0, C])
    if not len(ids):
        return Context(valid, features, cell, (btc, False))
    data = p.x[index - HISTORY : index + WEEK][:, ids]
    c, q, buy, high, low = (data[:, :, k] for k in (C, Q, BUY, H, L))
    tick = HISTORY + np.arange(WEEK)
    last = c[tick - 1]
    sigma = graph.sigma
    change = np.diff(np.log(c), axis=0, prepend=np.nan)
    history = _windows(change, tick, 112)
    # Reject unit changes across missing blocks too. Only earlier observations may be carried
    # here, solely for detecting a jump. Never impute signals or actual fills.
    last_idx = np.maximum.accumulate(np.where(np.isfinite(c), np.arange(len(c))[:, None], -1), axis=0)
    bridged = np.where(last_idx >= 0, c[np.maximum(last_idx, 0), np.arange(c.shape[1])], np.nan)
    jump = np.abs(np.diff(np.log(bridged), axis=0, prepend=np.nan)) >= np.log(2.0)
    turnover = _windows(q, tick, 4)
    daily = turnover.sum(axis=2)
    recent = q[tick - 1]
    normal = _windows(q, tick, 28)
    # Differences are allowed only far from the decision. Re-listings must warm up again.
    ok = (
        (np.isfinite(history).sum(axis=2) >= 108)
        & np.isfinite(history[:, :, -8:]).all(axis=2)
        & np.isfinite(c[tick - 113])
        & ~_windows(jump, tick, 112).any(axis=2)
        & (daily >= 2_000_000)
        & (recent >= 300_000)
        & ((normal >= 500_000).sum(axis=2) >= 14)
    )
    one = change[tick - 1] / sigma
    day = np.log(last / c[tick - 5]) / (2 * sigma)
    trend = np.log(last / c[tick - 29]) / (np.sqrt(28) * sigma)
    loc = (2 * last - high[tick - 1] - low[tick - 1]) / np.maximum(1e-12, high[tick - 1] - low[tick - 1])
    flow = buy[tick - 1] / recent
    before = (_windows(buy, tick, 4).sum(axis=2) - buy[tick - 1]) / (daily - recent)
    burst = np.log(recent / np.maximum(1, mean(normal, 2)))
    ok &= np.isfinite(trend) & np.isfinite(day) & np.isfinite(flow) & np.isfinite(before)
    # Never substitute zero return for a missing neighbour.
    peer_day = np.where(ok, day, np.nan)[:, graph.near]
    peer = mean(peer_day, 2)
    enough = ok & (np.isfinite(peer_day).sum(axis=2) >= 3)
    enough &= enough.sum(axis=1, keepdims=True) >= 6
    cross = np.where(enough, np.clip(day, -5, 5), np.nan)
    market = mean(cross, 1)[:, None]
    breadth = mean(np.sign(cross), 1)[:, None]
    dev = np.sqrt(mean((cross - market) ** 2, 1))[:, None]
    skew = mean(np.clip((cross - market) / np.maximum(0.3, dev), -3, 3) ** 3, 1)[:, None]
    relative_flow = (flow - mean(np.where(enough, flow, np.nan), 1)[:, None]) * 10
    gap = np.clip(peer - day, -4, 4)
    improve = np.clip((flow - before) * 8, -4, 4)
    buy_rate = (flow - 0.5) * 8
    drift = market - day
    sync = graph.affinity[None]
    market_btc = p.x[index + np.arange(WEEK) - 1, 0, C] / p.x[index + np.arange(WEEK) - 29, 0, C]
    btc7 = np.nan_to_num(np.log(market_btc) * 10)[:, None]
    arrays = (
        np.ones_like(gap),
        gap,
        peer,
        drift,
        one,
        improve,
        buy_rate,
        burst,
        loc,
        sync,
        np.log(sigma / 0.02),
        trend,
        market,
        breadth,
        dev,
        skew,
        btc7,
        gap * improve,
        gap * sync,
        gap * market,
        gap * dev,
        day * loc,
        burst * improve,
        burst * gap,
        relative_flow,
    )
    matrix = np.stack(np.broadcast_arrays(*arrays), axis=2)
    enough &= np.isfinite(matrix).all(axis=2)
    features[:, ids] = np.where(enough[:, :, None], np.clip(matrix, -4, 4), 0.0)
    valid[:, ids] = enough
    groups = (gap > 0, peer > 0, improve > 0, sync > 0.45, breadth > 0, dev > 1.0)
    labels = sum((np.asarray(v, dtype=np.uint8) << i) for i, v in enumerate(groups))
    cell[:, ids] = np.where(enough, labels, 0)
    return Context(valid, features, cell, (btc, bool(breadth[0, 0] > 0)))

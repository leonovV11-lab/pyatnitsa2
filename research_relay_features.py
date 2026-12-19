"""Causal multi-venue predictors. All windows end before the hourly decision timestamp."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research_relay_data import BUY, HISTORY, KC, KV, UC, UV, C, Panel, Q, V

FAMILIES = (
    "krw_demand",
    "usd_demand",
    "two_venues",
    "premium_fade",
    "price_relay",
    "flow_relay",
    "absorption",
    "impact_reversal",
    "compression",
    "persistent_flow",
    "exhaustion",
    "acceleration",
)
AUX = (
    "relative_strength",
    "taker_change",
    "turnover",
    "downside",
    "pull_to_vwap",
    "quiet",
    "seasonal_flow",
    "close_location",
)
GATES = (
    "all",
    "btc_up",
    "btc_down",
    "broad",
    "narrow",
    "volatile",
    "calm",
    "expansion",
    "positive_flow",
    "recovery",
)
WINDOWS = (6, 12, 24, 48)
CONFIRM = (3, 9, 24, 72)
WEIGHTS = (0.2, 0.5, 1.0, 2.0)
STEP = 6


def first_count() -> int:
    return len(FAMILIES) * len(WINDOWS)


def confirm_count() -> int:
    return len(AUX) * len(CONFIRM)


SCORES = first_count() * confirm_count() * len(WEIGHTS)


@dataclass(frozen=True)
class Signals:
    main: np.ndarray  # [predictor, decision, asset]
    aux: np.ndarray
    gates: np.ndarray  # [gate, decision]


def span_sum(x: np.ndarray, end: np.ndarray, n: int, minimum: int | None = None) -> np.ndarray:
    """Sum the last n bars, with an explicit minimum count. end is exclusive."""
    if n < 1 or (end < n).any() or (end > len(x)).any():
        raise ValueError("Invalid trailing window")
    ok = np.isfinite(x)
    data = np.zeros((len(x) + 1,) + x.shape[1:], dtype=float)
    count = np.zeros(data.shape, dtype=np.int32)
    np.cumsum(np.where(ok, x, 0.0), axis=0, out=data[1:])
    np.cumsum(ok, axis=0, out=count[1:])
    return np.where(
        count[end] - count[end - n] >= (n if minimum is None else minimum), data[end] - data[end - n], np.nan
    )


def _mean(x: np.ndarray) -> np.ndarray:
    n = np.isfinite(x).sum(axis=-1, keepdims=True)
    return np.where(n, np.where(np.isfinite(x), x, 0).sum(axis=-1, keepdims=True) / np.maximum(n, 1), np.nan)


def _scale(x: np.ndarray) -> np.ndarray:
    valid = np.isfinite(x)
    z = x - _mean(x)
    sd = np.sqrt(_mean(z * z))
    return np.where(
        valid & (valid.sum(axis=1, keepdims=True) >= 3), np.clip(z / np.maximum(sd, 1e-8), -3, 3), np.nan
    )


def _relative(x: np.ndarray) -> np.ndarray:
    return x - _mean(x)


def _relay(source: np.ndarray, target: np.ndarray, end: np.ndarray, lag: int) -> np.ndarray:
    """For each follower take its strongest three past leaders on a six-hour clock.

    The latest training response ends one step before the decision. To predict the
    next response with lag d, use the observed driver ending d-1 steps ago.
    """
    base = int(end.min()) - lag - 112 - 1
    if base < 0:
        raise ValueError("Insufficient lead-lag history")
    a, b = source[base:-lag], target[base + lag :]
    left = np.where(np.isfinite(a), a, 0.0)[:, :, None]
    right = np.where(np.isfinite(b), b, 0.0)[:, None, :]
    both = np.isfinite(a)[:, :, None] & np.isfinite(b)[:, None, :]
    last = end - base - lag

    def rolling(v: np.ndarray) -> np.ndarray:
        sums = np.empty((len(v) + 1,) + v.shape[1:], dtype=np.float64)
        sums[0] = 0.0
        np.cumsum(v, axis=0, out=sums[1:])
        return sums[last] - sums[last - 112]

    n = rolling(both)
    size = np.maximum(1, n)
    sx, sy = rolling(left * both), rolling(right * both)
    cov = rolling(left * right) - sx * sy / size
    sx2 = rolling(left**2 * both) - sx * sx / size
    sy2 = rolling(right**2 * both) - sy * sy / size
    corr = cov / np.sqrt(np.maximum(1e-16, sx2 * sy2))
    names = np.arange(corr.shape[1])
    corr[:, names, names] = -1.0
    driver = source[end - lag + 1, :, None]
    corr = np.where((n >= 90) & (corr > 0.05) & np.isfinite(driver), corr, 0.0)
    top = np.partition(corr, -3, axis=1)[:, -3:-2, :]
    weights = np.where(corr >= top, corr**2, 0.0)
    denom = weights.sum(axis=1)
    forecast = (np.nan_to_num(driver) * weights).sum(axis=1) / np.maximum(denom, 1e-10)
    return np.where(denom > 0, forecast, np.nan)


def _foreign(
    c: np.ndarray, units: np.ndarray, price: np.ndarray, volume: np.ndarray, end: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    # The same BTC pair converts the venue's prices into local units at that time.
    log_gap = np.log(price / c)
    log_gap -= log_gap[:, :1]
    log_gap[:, 0] = np.nan
    log_gap[np.abs(log_gap) > 0.16] = np.nan
    normal = span_sum(log_gap, end - n, 72, 48) / np.maximum(
        span_sum(np.isfinite(log_gap).astype(float), end - n, 72), 1
    )
    gap = log_gap[end - 1] - normal
    matched = np.isfinite(volume) & np.isfinite(units)
    volume, units = np.where(matched, volume, np.nan), np.where(matched, units, np.nan)
    ratio = np.log((span_sum(volume, end, n) + 1e-10) / (span_sum(units, end, n) + 1e-10))
    ref = np.log((span_sum(volume, end - n, 168, 135) + 1e-10) / (span_sum(units, end - n, 168, 135) + 1e-10))
    demand = np.tanh((ratio - ref) / 1.5)
    return np.tanh(gap / 0.004) + 0.6 * demand, gap


def features(panel: Panel) -> Signals:
    c, units, q, buy, kc, kv, uc, uv = (panel.x[:, :, j] for j in (C, V, Q, BUY, KC, KV, UC, UV))
    end = np.arange(HISTORY, len(c), STEP)
    last = c[end - 1]
    hourly = np.diff(np.log(c), axis=0, prepend=np.nan)
    signed = 2 * buy / q - 1
    count_returns = np.maximum(1, span_sum(np.isfinite(hourly).astype(float), end, 168))
    count_volume = np.maximum(1, span_sum(np.isfinite(q).astype(float), end, 168))
    risk = np.sqrt(np.maximum(1e-8, span_sum(hourly**2, end, 168, 150) / count_returns))
    basevol = span_sum(q, end, 168, 150) / count_volume
    baseflow = span_sum(buy, end, 168, 150) / span_sum(q, end, 168, 150) * 2 - 1
    eligible = (q[end - 1] >= 1e6) & np.isfinite(last) & np.isfinite(risk) & np.isfinite(basevol)
    grid = np.arange(STEP, len(c) + 1, STEP)
    series = c[grid - 1]
    change = np.diff(np.log(series), axis=0, prepend=np.nan)
    price_move = _scale(change)
    flow_move = _scale(span_sum(buy, grid, 6) / span_sum(q, grid, 6))
    pos = end // STEP - 1
    raw = [[] for _ in FAMILIES]
    for h in WINDOWS:
        # Allow an additional complete hour for external publication and processing.
        k, k_gap = _foreign(c, units, kc, kv, end - 1, h)
        u, u_gap = _foreign(c, units, uc, uv, end - 1, h)
        movement = np.log(last / c[end - h - 1]) / (risk * np.sqrt(h))
        prev = np.log(c[end - h - 1] / c[end - 2 * h - 1]) / (risk * np.sqrt(h))
        m = _relative(movement)
        amt = span_sum(q, end, h)
        flow = 2 * span_sum(buy, end, h) / amt - 1
        surprise = flow - baseflow
        vol = np.log(amt / (h * basevol))
        above = np.log(last / (amt / span_sum(units, end, h))) / (risk * np.sqrt(h))
        prior_vol = np.sqrt(np.maximum(0, span_sum(hourly**2, end - h, h) / h)) / risk
        values = (
            k,
            u,
            np.minimum(k, u),
            -0.5 * (k_gap + u_gap),
            _relay(price_move, price_move, pos, h // STEP) - 0.3 * m,
            _relay(flow_move, price_move, pos, h // STEP) - 0.3 * m,
            -surprise * 5 + above + np.minimum(m, 0.0) + 0.3 * vol,
            -(m - 5 * surprise) / (1.0 + np.maximum(0.0, vol)),
            movement / (0.25 + prior_vol) + 0.2 * vol,
            surprise + 0.2 * span_sum(np.sign(signed), end, h) / h,
            -prev + above - 0.3 * vol,
            m - _relative(prev),
        )
        for bucket, value in zip(raw, values, strict=True):
            bucket.append(_scale(np.where(eligible, value, np.nan)))
    controls = [[] for _ in AUX]
    for h in CONFIRM:
        amt = span_sum(q, end, h)
        vol = np.log(amt / (h * basevol))
        scale = np.sqrt(h) * risk
        delta = np.log(last / c[end - h - 1]) / scale
        flow = 2 * span_sum(buy, end, h) / amt - 1
        past = sum(span_sum(signed, end - i * 168, h) for i in range(1, 5)) / (4 * h)
        recent = np.stack([c[end - 1 - (i * h // 8)] for i in range(9)])
        high, low = np.max(recent, axis=0), np.min(recent, axis=0)
        values = (
            delta,
            flow - baseflow,
            vol,
            -np.sqrt(np.maximum(0.0, span_sum(np.minimum(hourly, 0.0) ** 2, end, h))) / scale,
            np.log((amt / span_sum(units, end, h)) / last) / scale,
            -np.sqrt(np.maximum(0.0, span_sum(hourly**2, end, h))) / scale,
            past,
            (last - low) / np.maximum(high - low, 1e-10),
        )
        for bucket, value in zip(controls, values, strict=True):
            bucket.append(_scale(np.where(eligible, value, np.nan)))
    btc = last[:, 0] / c[end - 169, 0] - 1
    breadth = _mean(np.where(np.isfinite(c[end - 25]), np.sign(last - c[end - 25]), np.nan)).ravel()
    volratio = _mean(np.sqrt(np.maximum(0, span_sum(hourly**2, end, 24) / 24)) / risk).ravel()
    rush = _mean(span_sum(q, end, 24) / (24 * basevol)).ravel()
    buying = _mean(span_sum(signed, end, 6)).ravel()
    bounce = _mean(np.log(last / c[end - 7])).ravel()
    gates = np.stack(
        (
            np.ones(len(end), bool),
            btc > 0,
            btc <= 0,
            breadth > 0.1,
            breadth < -0.1,
            volratio > 1.0,
            volratio <= 1.0,
            rush > 1.0,
            buying > 0,
            (bounce > 0) & (btc < 0.03),
        )
    )
    return Signals(
        np.asarray(raw, dtype=np.float32).reshape(first_count(), len(end), -1),
        np.asarray(controls, dtype=np.float32).reshape(confirm_count(), len(end), -1),
        gates,
    )


def scores(signals: Signals, ids: np.ndarray) -> np.ndarray:
    """One selected ticker per clock. 0 is cash, tickers start at 1."""
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids >= SCORES)):
        raise ValueError("Invalid score identifier")
    idx, weight = np.divmod(ids, len(WEIGHTS))
    primary, extra = np.divmod(idx, confirm_count())
    value = (
        signals.main[primary] + signals.aux[extra] * np.asarray(WEIGHTS, dtype=np.float32)[weight, None, None]
    )
    value[~np.isfinite(value)] = -np.inf
    best = value.argmax(axis=2)
    return np.where(np.take_along_axis(value, best[:, :, None], axis=2)[:, :, 0] > 0, best + 1, 0).astype(
        np.uint8
    )

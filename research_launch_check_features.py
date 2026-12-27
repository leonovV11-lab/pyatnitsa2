"""Independent, single-symbol audit of a seven-day Binance 5m feature panel.

The reference explicitly traverses the other assets, fits the regression with
the standard library, and computes the between-bar VWAP term by subtraction.
It does not read archives, train forecasts, or import the vectorized predictor.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, log, log1p, nan, sqrt, ulp
from statistics import fmean, linear_regression, pvariance

import numpy as np

_NAMES = [
    "r15m",
    "r1h",
    "r4h",
    "r24h",
    "vol24h",
    "compression",
    "high_gap",
    "turnover_change",
    "hour_share",
    "log_turnover",
    "log_trades",
    "beta",
    "market_1h",
    "market_4h",
    "breadth_4h",
    "residual_1h",
    "residual_4h",
    "flow_15m",
    "flow_1h",
    "flow_4h",
    "flow_24h",
    "flow_change",
    "relative_flow",
    "base_flow_1h",
    "base_flow_4h",
    "early_sell",
    "late_sell",
    "sell_fade",
    "buy_response",
    "sequence",
    "phase_coverage",
    "vwap_inside",
    "vwap_across",
    "vwap_shift",
    "vwap_coverage",
]


def _limit(x: float, bound: float) -> float:
    return max(-bound, min(x, bound))


def _valid_prices(asset: np.ndarray) -> np.ndarray:
    opening, high, low, closing = asset[:, :4].T
    return (
        np.isfinite(asset[:, :4]).all(axis=1)
        & (low > 0)
        & (np.minimum(opening, closing) >= low)
        & (np.maximum(opening, closing) <= high)
    )


def _liquid(asset: np.ndarray, complete: np.ndarray) -> bool:
    q = asset[1728:, 5]
    n = asset[2004:, 6]
    return bool(
        complete.all()
        and np.isfinite(q).all()
        and (q >= 0).all()
        and q[-1] > 0
        and 1_000_000 <= q.sum() < np.inf
        and q[-12:].sum() >= 20_000
        and np.isfinite(n).all()
        and (n >= 0).all()
        and (n == np.trunc(n)).all()
        and 50 <= n.sum() < np.inf
    )


def _imbalance(rows: np.ndarray, col: int = 5) -> float:
    all_vol = rows[:, col]
    takers = rows[:, col + 3]
    if not ((takers >= 0) & (takers <= all_vol) & np.isfinite(all_vol)).all():
        return nan
    total = fsum(all_vol)
    if total == 0:
        return nan
    return 2 * (fsum(takers) / total) - 1


def _past(asset: np.ndarray, complete: np.ndarray) -> np.ndarray:
    # The final estimation close is 48 bars before the decision. These assets
    # do not have to meet the separate liquidity requirements at decision time.
    starts = np.arange(0, 1968, 12)
    good = np.logical_and.reduceat(complete[:1968], starts)
    q = np.add.reduceat(asset[:1968, 5], starts)[1:]
    counts = np.add.reduceat(asset[:1968, 6], starts)[1:]
    valid = good[1:] & good[:-1] & (q >= 20_000) & (counts >= 50)
    closes = asset[starts + 11, 3]
    x = np.diff(closes) / closes[:-1]
    x[~valid | ~np.isfinite(q) | ~np.isfinite(counts)] = np.nan
    return np.minimum(0.1, np.maximum(-0.1, x))


def _recent(asset: np.ndarray) -> np.ndarray:
    starts = np.arange(0, 48, 3)
    q = np.add.reduceat(asset[1968:, 5], starts)
    trades = np.add.reduceat(asset[1968:, 6], starts)
    c = asset[np.r_[1967, starts + 1970], 3]
    r = np.diff(c) / c[:-1]
    r[~((q >= 5_000) & (trades >= 12))] = np.nan
    return np.minimum(0.1, np.maximum(-0.1, r))


def _means(paths: list[np.ndarray], size: int) -> np.ndarray:
    out = np.full(size, np.nan)
    if len(paths) >= 2:
        for j, values in enumerate(np.stack(paths, axis=1)):
            subset = values[np.isfinite(values)]
            if len(subset) >= 2:
                out[j] = fmean(subset)
    return out


@dataclass(frozen=True)
class _Peers:
    slope: float
    hourly: float
    four: float
    breadth: float
    flow: float
    quarter: np.ndarray


def _peers(bars: np.ndarray, idx: int, own_past: np.ndarray) -> _Peers:
    training, last_four = [], []
    hourly, four, signs, flow = [], [], [], []
    for j in range(bars.shape[1]):
        if j == idx:
            continue
        asset = bars[:, j]
        complete = _valid_prices(asset)
        training.append(_past(asset, complete))
        if not _liquid(asset, complete):
            continue
        last_four.append(_recent(asset))
        c = asset[:, 3]
        hourly.append(_limit(c[2015] / c[2003] - 1, 0.1))
        four.append(_limit(c[2015] / c[1967] - 1, 0.1))
        signs.append(np.sign(four[-1]))
        imbalance = _imbalance(asset[2004:])
        if isfinite(imbalance):
            flow.append(imbalance)

    past = _means(training, 163)
    joint = np.isfinite(past) & np.isfinite(own_past)
    x = past[joint].tolist()
    slope = 0.0
    if len(x) >= 48 and pvariance(x) >= 1e-8:
        fitted = linear_regression(x, own_past[joint].tolist())
        slope = min(4.0, max(-2.0, fitted.slope))
    return _Peers(
        slope,
        fmean(hourly) if len(hourly) >= 2 else 0.0,
        fmean(four) if len(four) >= 2 else 0.0,
        fmean(signs) if len(signs) >= 2 else 0.0,
        fmean(flow) if len(flow) >= 2 else nan,
        _means(last_four, 16),
    )


def _consistent(row: np.ndarray) -> bool:
    _, hi, lo, _, volume, turnover, count, buy, paid = row.tolist()
    if not all(map(isfinite, (volume, turnover, count, buy, paid))):
        return False
    if count < 0 or not count.is_integer() or (count == 0) != (turnover == 0):
        return False
    slack = 1e-8 * count + 8 * ulp(turnover)
    for qty, cost in ((buy, paid), (volume - buy, turnover - paid)):
        if qty < 0 or cost < 0 or (qty == 0) != (cost == 0):
            return False
        if not lo * qty - slack <= cost <= hi * qty + slack:
            return False
    return True


def _contrast(group: np.ndarray, scale: float) -> tuple[float, float] | None:
    buys, sells = [], []
    for _, _, _, _, v, q, n, bv, bq in group.tolist():
        if n < 3 or min(bq, q - bq) < q * (0.05 - 1e-14):
            return None
        buys.append((bv, bq))
        sells.append((v - bv, q - bq))
    bv, bq = map(fsum, zip(*buys))
    sv, sq = map(fsum, zip(*sells))
    unit = scale * (bq + sq) / (bv + sv)
    inside = fsum(
        (a / bv + b / sv) * (x / a - y / b) / 2
        for (a, x), (b, y) in zip(buys, sells, strict=True)
    )
    # The unscaled gap is just the difference between two observed average prices.
    across = (bq / bv - sq / sv) - inside
    return _limit(inside / unit, 5), _limit(across / unit, 5)


def _phases(asset: np.ndarray, peers: _Peers, sigma: float) -> dict[str, float]:
    early, late, buys = [], [], []
    inside, first_three, last_hour = [], [], []
    for i in range(16):
        start = 1968 + i * 3
        part = asset[start : start + 3]
        if (
            fsum(part[:, 5]) < 5_000
            or fsum(part[:, 6]) < 12
            or not all(map(_consistent, part))
        ):
            continue
        contrast = _contrast(part, sigma)
        if contrast is not None:
            inside.append(contrast[0])
            (first_three if i < 12 else last_hour).append(contrast[1])
        d = _imbalance(part)
        if not (0.05 - 1e-14 <= abs(d) <= 0.35 + 1e-14) or not isfinite(
            peers.quarter[i]
        ):
            continue
        observed = _limit(asset[start + 2, 3] / asset[start - 1, 3] - 1, 0.1)
        excess = observed - peers.slope * peers.quarter[i]
        response = _limit(excess / sigma / d, 5)
        if i < 12 and d < 0:
            (early if i < 6 else late).append(response)
        elif i >= 12 and d > 0:
            buys.append(response)
    fade = fmean(early) - fmean(late) if early and late else 0.0
    return {
        "early_sell": fmean(early) if early else 0.0,
        "late_sell": fmean(late) if late else 0.0,
        "sell_fade": fade,
        "buy_response": fmean(buys) if buys else 0.0,
        "sequence": max(0.0, fade) * max(0.0, fmean(buys)) if buys else 0.0,
        "phase_coverage": float(bool(early and late and buys)),
        "vwap_inside": fmean(inside) if inside else 0.0,
        "vwap_across": fmean(first_three + last_hour) if inside else 0.0,
        "vwap_shift": fmean(last_hour) - fmean(first_three)
        if last_hour and first_three
        else 0.0,
        "vwap_coverage": len(inside) / 16,
    }


def _rms(values: list[float]) -> float:
    return sqrt(fmean(x * x for x in values))


def reference(bars: np.ndarray, idx: int) -> dict[str, float | bool]:
    """Reconstruct 35 individual features and both filters without future rows."""
    if (
        not isinstance(bars, np.ndarray)
        or bars.ndim != 3
        or bars.dtype != np.float64
        or bars.shape[0] != 2016
        or bars.shape[2] != 9
        or not isinstance(idx, (int, np.integer))
        or isinstance(idx, bool)
        or not 0 <= idx < bars.shape[1]
    ):
        raise ValueError(
            "Expected a (2016, n, 9) float64 panel and a valid instrument index"
        )
    own = bars[:, idx]
    valid = _valid_prices(own)
    missing: dict[str, float | bool] = dict.fromkeys(_NAMES, 0.0)
    if not _liquid(own, valid):
        return {**missing, "market": False, "eligible": False}

    c = own[:, 3]
    high = max(own[1680:1968, 1])
    last = c[2015]
    ratio1 = last / c[2003]
    ratio4 = last / c[1967]
    eligible = bool(
        0.97 - 1e-14 <= ratio4 <= 1.0075 + 1e-14
        and ratio1 <= 1.005 + 1e-14
        and last <= high
    )
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        peers = _peers(bars, int(idx), _past(own, valid))
    returns = [_limit(c[t] / c[t - 3] - 1, 0.1) for t in range(1682, 2016, 3)]
    sigma = max(0.0005, _rms(returns[:96]))
    recent = max(0.0005, _rms(returns[96:]))
    q4 = fsum(own[1968:, 5])
    prior = fsum(own[1680:1968, 5])
    hour = _imbalance(own[2004:])
    values = {
        "r15m": returns[-1],
        "r1h": ratio1 - 1,
        "r4h": ratio4 - 1,
        "r24h": last / c[1727] - 1,
        "vol24h": _rms(returns[16:]),
        "compression": log(recent) - log(sigma),
        "high_gap": last / high - 1,
        "turnover_change": _limit(log1p(q4 / 4) - log1p(prior / 24), 5)
        if prior >= 0
        else 0.0,
        "hour_share": fsum(own[2004:, 5]) / q4,
        "log_turnover": log1p(fsum(own[1728:, 5])),
        "log_trades": log1p(fsum(own[2004:, 6])),
        "beta": peers.slope,
        "market_1h": peers.hourly,
        "market_4h": peers.four,
        "breadth_4h": peers.breadth,
        "residual_1h": ratio1 - 1 - peers.slope * peers.hourly,
        "residual_4h": ratio4 - 1 - peers.slope * peers.four,
        "flow_15m": _imbalance(own[2013:]),
        "flow_1h": hour,
        "flow_4h": _imbalance(own[1968:]),
        "flow_24h": _imbalance(own[1728:]),
        "flow_change": hour - _imbalance(own[1968:2004]),
        "relative_flow": hour - peers.flow,
        "base_flow_1h": _imbalance(own[2004:], 4),
        "base_flow_4h": _imbalance(own[1968:], 4),
    }
    values.update(_phases(own, peers, sigma))
    result: dict[str, float | bool] = {
        name: float(value) if isfinite(value) else 0.0 for name, value in values.items()
    }
    return {**result, "market": True, "eligible": eligible}

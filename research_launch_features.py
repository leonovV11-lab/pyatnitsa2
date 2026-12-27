"""Causal Binance spot features at the end of seven complete days of 5m bars.

Rows are ordered oldest first. Columns follow research_crossspot_data.FIELDS:
open, high, low, close, base, quote, trades, taker base, taker quote.
All price changes are fractions. VWAP contrasts describe completed trades,
not a quoted spread, depth, ownership, or the arrival order inside a bar.
"""

from __future__ import annotations

import numpy as np

BASE = (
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
)
FLOW = (
    "flow_15m",
    "flow_1h",
    "flow_4h",
    "flow_24h",
    "flow_change",
    "relative_flow",
    "base_flow_1h",
    "base_flow_4h",
)
PHASE = (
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
)

_HOURS = 7 * 24
_HOUR = 12
_HORIZON = 4 * _HOUR
_DAY = 24 * _HOUR
_HISTORY = _HOURS * _HOUR
_SIGMA_FLOOR = 0.0005


def _hours(bars: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the long strided panel in cache-sized blocks, not once per feature."""
    n = bars.shape[1]
    prices = np.empty((_HOURS, n), dtype=bool)
    turnover = np.empty((_HOURS, n))
    trades = np.empty_like(turnover)
    for hour in range(0, _HOURS, 8):
        group = slice(hour, hour + 8)
        rows = bars[hour * _HOUR : (hour + 8) * _HOUR]
        op, high, low, close = np.moveaxis(rows[..., :4], -1, 0)
        # The bounds reject NaN, infinity and nonpositive prices on any field.
        valid = (
            (low > 0)
            & (high < np.inf)
            & (low <= op)
            & (low <= close)
            & (high >= op)
            & (high >= close)
        )
        prices[group] = valid.reshape(8, _HOUR, n).all(axis=1)
        turnover[group] = rows[..., 5].reshape(8, _HOUR, n).sum(axis=1)
        trades[group] = rows[..., 6].reshape(8, _HOUR, n).sum(axis=1)
    return prices, turnover, trades


def _others(x: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equal-weight leave-one-out benchmark along the last (asset) axis."""
    values = np.where(valid, x, 0.0)
    count = valid.sum(axis=-1, keepdims=True) - valid
    mean = (values.sum(axis=-1, keepdims=True) - values) / np.maximum(count, 1)
    return np.where(count >= 2, mean, 0.0), count >= 2


def _beta(
    closes: np.ndarray, prices: np.ndarray, q: np.ndarray, n: np.ndarray
) -> np.ndarray:
    """OLS slope with intercept. Membership is historical, never today's universe."""
    hourly = closes[_HOUR - 1 : -_HORIZON : _HOUR]
    returns = np.clip(hourly[1:] / hourly[:-1] - 1, -0.10, 0.10)
    good = prices[:-5] & prices[1:-4]
    good &= (
        (q[1:-4] >= 20_000)
        & np.isfinite(q[1:-4])
        & (n[1:-4] >= 50)
        & np.isfinite(n[1:-4])
    )
    benchmark, peers = _others(returns, good)
    mask = good & peers
    count = mask.sum(axis=0)
    x, y = np.where(mask, benchmark, 0.0), np.where(mask, returns, 0.0)
    x -= x.sum(axis=0) / np.maximum(count, 1)
    x[~mask] = 0
    squares = (x * x).sum(axis=0)
    slope = (x * y).sum(axis=0) / squares
    return np.where(
        (count >= 48) & (squares >= count * 1e-8), np.clip(slope, -2, 4), 0.0
    )


def _average(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, x, 0.0).sum(axis=0) / np.maximum(mask.sum(axis=0), 1)


def _flow(rows: np.ndarray, market: np.ndarray) -> dict[str, np.ndarray]:
    def signed(
        start: int, end: int | None = None, col: int = 5
    ) -> tuple[np.ndarray, np.ndarray]:
        volume, buy = rows[start:end, :, col], rows[start:end, :, col + 3]
        total = volume.sum(axis=0)
        valid = (
            (total > 0)
            & np.isfinite(total)
            & ((buy >= 0) & (buy <= volume)).all(axis=0)
        )
        return np.where(valid, 2 * buy.sum(axis=0) / total - 1, 0.0), valid

    hour, active = signed(-_HOUR)
    before, prior = signed(-_HORIZON, -_HOUR)
    others, peers = _others(hour, market & active)
    return {
        "flow_15m": signed(-3)[0],
        "flow_1h": hour,
        "flow_4h": signed(-_HORIZON)[0],
        "flow_24h": signed(-_DAY)[0],
        "flow_change": np.where(active & prior, hour - before, 0.0),
        "relative_flow": np.where(active & peers, hour - others, 0.0),
        "base_flow_1h": signed(-_HOUR, col=4)[0],
        "base_flow_4h": signed(-_HORIZON, col=4)[0],
    }


def _phase(
    rows: np.ndarray,
    change: np.ndarray,
    beta: np.ndarray,
    sigma: np.ndarray,
    market: np.ndarray,
) -> dict[str, np.ndarray]:
    """Six early, six later and four final closed 15m blocks, each with three 5m candles."""
    block = rows.reshape(16, 3, len(market), 9)
    _, high, low, _, v, q, trades, vb, qb = np.moveaxis(block, -1, 0)
    vs, qs = v - vb, q - qb
    # The optional flow inputs must agree with the reported trading range.
    slack = trades * 1e-8 + 8 * np.spacing(q)
    good = (trades >= 0) & (trades == np.floor(trades)) & np.isfinite(trades)
    good &= (trades > 0) == (q > 0)
    for qty, paid in ((vb, qb), (vs, qs)):
        good &= (qty >= 0) & (paid >= 0) & ((qty > 0) == (paid > 0))
        good &= (paid >= low * qty - slack) & (paid <= high * qty + slack)
    amount = q.sum(axis=1)
    liquid = market & (amount >= 5_000) & (trades.sum(axis=1) >= 12)
    benchmark, peers = _others(change, liquid)
    valid = liquid & good.all(axis=1)
    imbalance = 2 * qb.sum(axis=1) / amount - 1
    magnitude = np.abs(imbalance)
    moderate = valid & peers & (magnitude >= 0.05 - 1e-14) & (magnitude <= 0.35 + 1e-14)
    # A smaller signed response to sells, followed by a positive response to buys.
    response = np.clip((change - beta * benchmark) / (sigma * imbalance), -5, 5)
    sellers = moderate & (imbalance < 0)
    buyers = moderate[12:] & (imbalance[12:] > 0)
    early = _average(response[:6], sellers[:6])
    late = _average(response[6:12], sellers[6:12])
    buy = _average(response[12:], buyers)
    two_sells = sellers[:6].any(axis=0) & sellers[6:12].any(axis=0)
    fade = np.where(two_sells, early - late, 0.0)
    covered = two_sells & buyers.any(axis=0)

    # Decompose P_buy - P_sell exactly before normalization and clipping:
    # mean weights times price differences + weight differences times mean prices.
    # Centering prices in the second sum is valid because both sets of weights sum to 1.
    support = valid & (
        (trades >= 3) & (qb >= (0.05 - 1e-14) * q) & (qs >= (0.05 - 1e-14) * q)
    ).all(axis=1)
    pb, ps = qb / vb, qs / vs
    wb, ws = vb / vb.sum(axis=1, keepdims=True), vs / vs.sum(axis=1, keepdims=True)
    vwap = amount / v.sum(axis=1)
    inside = ((wb + ws) * (pb - ps) / 2).sum(axis=1)
    across = ((wb - ws) * ((pb + ps) / 2 - vwap[:, None, :])).sum(axis=1)
    inside = np.clip(inside / (vwap * sigma), -5, 5)
    across = np.clip(across / (vwap * sigma), -5, 5)
    shift = _average(across[12:], support[12:]) - _average(across[:12], support[:12])
    return {
        "early_sell": early,
        "late_sell": late,
        "sell_fade": fade,
        "buy_response": buy,
        "sequence": np.maximum(0, fade) * np.maximum(0, buy),
        "phase_coverage": covered.astype(np.float64),
        "vwap_inside": _average(inside, support),
        "vwap_across": _average(across, support),
        "vwap_shift": np.where(
            support[12:].any(axis=0) & support[:12].any(axis=0), shift, 0.0
        ),
        "vwap_coverage": support.mean(axis=0),
    }


def snapshot(bars: np.ndarray) -> dict[str, np.ndarray]:
    """Return 35 float vectors, the active universe and its pre-breakout subset."""
    if (
        not isinstance(bars, np.ndarray)
        or bars.ndim != 3
        or bars.shape[0] != _HISTORY
        or bars.shape[2] != 9
        or bars.dtype != np.float64
    ):
        raise ValueError(
            "Expected exactly 2016 closed spot bars × assets × 9 float64 fields"
        )
    # Missing feeds and one-sided markets are represented explicitly in masks.
    # Never propagate an undefined quotient to the predictor or mutate the input.
    with np.errstate(all="ignore"):
        prices, q, trades = _hours(bars)
        close = bars[..., 3]
        last = close[-1]
        day = q[-24:].sum(axis=0)
        hour_trades = bars[-_HOUR:, :, 6]
        market = (
            prices.all(axis=0)
            & (bars[-_DAY:, :, 5] >= 0).all(axis=0)
            & (day >= 1_000_000)
            & np.isfinite(day)
            & (q[-1] >= 20_000)
            & (trades[-1] >= 50)
            & np.isfinite(trades[-1])
            & ((hour_trades >= 0) & (hour_trades == np.floor(hour_trades))).all(axis=0)
            & (bars[-1, :, 5] > 0)
        )
        prior_high = bars[-_DAY - _HORIZON : -_HORIZON, :, 1].max(axis=0)
        ratio1, ratio4 = last / close[-_HOUR - 1], last / close[-_HORIZON - 1]
        eligible = (
            market
            & (ratio4 >= 0.97 - 1e-14)
            & (ratio4 <= 1.0075 + 1e-14)
            & (ratio1 <= 1.005 + 1e-14)
            & (last <= prior_high)
        )

        beta = _beta(close, prices, q, trades)
        quarter = close[-_DAY - _HORIZON - 1 :: 3]
        r = np.clip(quarter[1:] / quarter[:-1] - 1, -0.1, 0.1)
        sigma = np.maximum(_SIGMA_FLOOR, np.sqrt(np.mean(r[:-16] ** 2, axis=0)))
        recent = np.maximum(_SIGMA_FLOOR, np.sqrt(np.mean(r[-16:] ** 2, axis=0)))
        r1, r4 = ratio1 - 1, ratio4 - 1
        market1 = _others(np.clip(r1, -0.1, 0.1), market)[0]
        market4 = _others(np.clip(r4, -0.1, 0.1), market)[0]
        turnover = q[-4:].sum(axis=0)
        prior = q[-28:-4].sum(axis=0)
        change = np.log1p(turnover / 4) - np.log1p(prior / 24)
        result = {
            "r15m": r[-1],
            "r1h": r1,
            "r4h": r4,
            "r24h": last / close[-_DAY - 1] - 1,
            "vol24h": np.sqrt(np.mean(r[-96:] ** 2, axis=0)),
            "compression": np.log(recent / sigma),
            "high_gap": last / prior_high - 1,
            "turnover_change": np.clip(change, -5, 5),
            "hour_share": q[-1] / turnover,
            "log_turnover": np.log1p(day),
            "log_trades": np.log1p(trades[-1]),
            "beta": beta,
            "market_1h": market1,
            "market_4h": market4,
            "breadth_4h": _others(np.sign(r4), market)[0],
            "residual_1h": r1 - beta * market1,
            "residual_4h": r4 - beta * market4,
        }
        result.update(_flow(bars[-_DAY:], market))
        result.update(_phase(bars[-_HORIZON:], r[-16:], beta, sigma, market))
        result = {
            name: np.where(market & np.isfinite(x), x, 0.0)
            for name, x in result.items()
        }
    return {**result, "market": market, "eligible": eligible}

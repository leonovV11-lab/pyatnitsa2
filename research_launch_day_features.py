"""Common-time cross-section built from the closed 24 hours, with no outcomes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from research_launch_day_source import DAY, STEP

# Explicit base symbols keep JUP, SYRUP, etc. in the investable universe.
EXCLUDED = (
    frozenset(
        [
            "AUD",
            "BRL",
            "PLN",
            "TRY",
            "RUB",
            "EUR",
            "MXN",
            "GBP",
            "NGN",
            "UAH",
            "ZAR",
            "HKD",
            "JPY",
            "CNY",
            "AED",
            "INR",
            "ARS",
            "COP",
            "CZK",
            "PEN",
            "AZN",
            "USDT",
            "USDC",
            "FDUSD",
            "BUSD",
            "TUSD",
            "DAI",
            "USDP",
            "USDS",
            "USDE",
            "USDEB",
            "USAT",
            "PYUSD",
            "USD1",
            "USDG",
            "UST",
            "USTC",
            "PAX",
            "RLUSD",
            "XUSD",
            "BFUSD",
            "RWUSD",
            "AEUR",
            "EURI",
            "EURT",
            "SUSD",
            "USDD",
            "USDN",
        ]
    )
    | {
        s + direction
        for s in (
            "1INCH",
            "AAVE",
            "ADA",
            "BCH",
            "BNB",
            "BTC",
            "DOT",
            "EOS",
            "ETH",
            "FIL",
            "LINK",
            "LTC",
            "SUSHI",
            "SXP",
            "TRX",
            "UNI",
            "XLM",
            "XRP",
            "XTZ",
            "YFI",
        )
        for direction in ("UP", "DOWN")
    }
    | {s + d for s in ("", "BNB", "EOS", "ETH", "XRP") for d in ("BULL", "BEAR")}
)

FIELDS = (
    "ret_15m",
    "ret_1h",
    "ret_4h",
    "ret_24h",
    "draw_1h",
    "range_4h",
    "where_24h",
    "vol_1h",
    "vol_24h",
    "compression",
    "turnover_log",
    "turnover_shift",
    "spike",
    "dominance",
    "imbalance_1h",
    "flow_change",
    "illiquidity",
    "last_wick",
    "relative_1h",
    "relative_4h",
    "relative_btc",
    "median_1h",
    "median_4h",
    "breadth",
    "dispersion",
    "btc_4h",
    "btc_available",
    "block_hour",
    "weekend",
)


@dataclass(frozen=True)
class Context:
    tick: int
    names: tuple[str, ...]
    ids: np.ndarray
    prices: np.ndarray
    turnover: np.ndarray
    features: np.ndarray
    meta: dict

    def offers(self, capital: float) -> np.ndarray:
        if not math.isfinite(capital) or capital <= 0:
            raise ValueError("expected positive account")
        return np.minimum(0.1 * capital, 0.001 * self.turnover)


def context(tick: int, names: tuple[str, ...], h: np.ndarray) -> Context:
    if (
        tick % STEP
        or not names
        or tuple(sorted(set(names))) != names
        or h.shape != (DAY, len(names), 9)
        or len({s[-4:] for s in names}) != 1
        or names[0][-4:] not in ("USDT", "USDC")
    ):
        raise ValueError("expected one sorted market at a single timestamp")
    # One row is a verified bar or entirely missing. The future is never an input.
    known = np.isfinite(h[:, :, 3])
    complete = np.asarray(known.all(axis=0))
    excluded = np.array([s[:-4] in EXCLUDED for s in names])
    hour = h[-12:, :, 5].sum(0)
    active = h[-12:, :, 6] > 0
    take = (
        ~excluded
        & complete
        & (h[:, :, 5].sum(0) >= 500_000)
        & (hour >= 20_000)
        & (active.sum(0) >= 10)
        & active[-1]
    )
    ids = np.flatnonzero(take)
    meta = {
        "tick": tick,
        "indexed": len(names),
        "observed": int(known.any(0).sum()),
        "complete": int(complete.sum()),
        "excluded": int((complete & excluded).sum()),
        "illiquid": int((complete & ~excluded & ~take).sum()),
        "eligible": len(ids),
    }
    price = h[-1, ids, 3]
    turnover = hour[ids]
    if not len(ids):
        return Context(
            tick, names, ids, price, turnover, np.empty((0, len(FIELDS))), meta
        )
    op, hi, lo, c, _, q, _, _, b = h[:, ids, :].transpose(2, 0, 1)
    if not np.all(np.isfinite(h[:, ids])) or (lo <= 0).any():
        raise ValueError("malformed eligible history")
    r15, r1, r4 = [price / c[-1 - i] - 1 for i in (3, 12, 48)]
    r24 = price / op[0] - 1
    hourly_high = hi[-12:].max(0)
    d1 = price / hourly_high - 1
    span = hi[-48:].max(0) / lo[-48:].min(0) - 1
    daily_low = lo.min(0)
    width = hi.max(0) - daily_low
    where = np.divide(
        price - daily_low, width, out=np.full_like(price, 0.5), where=width > 0
    )
    diffs = np.diff(np.log(c), axis=0)
    vol1 = np.sqrt(np.mean(diffs[-12:] ** 2, axis=0))
    vol24 = np.sqrt(np.mean(diffs**2, axis=0))
    pressure = 2 * b[-12:].sum(0) / turnover - 1
    previous = q[:-12].sum(0)
    old = np.divide(
        b[:-12].sum(0), previous, out=np.full_like(price, 0.5), where=previous > 0
    )
    change = pressure - (2 * old - 1)
    med1, med4 = np.median(r1), np.median(r4)
    btc = "BTC" + names[0][-4:]
    btc_col = names.index(btc) if btc in names else None
    ok = btc_col is not None and bool(complete[btc_col])
    btc4 = (
        float(h[-1, btc_col, 3] / h[-49, btc_col, 3] - 1)
        if ok and btc_col is not None
        else 0.0
    )

    def common(x):
        return np.full(len(ids), x, float)

    voltop = np.quantile(r1, [0.25, 0.75])
    x = np.column_stack(
        (
            r15,
            r1,
            r4,
            r24,
            d1,
            span,
            where,
            vol1,
            vol24,
            vol1 / (vol24 + 1e-8),
            np.log(turnover),
            np.log1p(23 * turnover / (1 + previous)),
            q[-1] / turnover,
            ((q[-12:] / turnover) ** 2).sum(0),
            pressure,
            change,
            np.sum(np.abs(diffs[-12:]), axis=0) * 1e5 / turnover,
            hi[-1] / price - 1,
            r1 - med1,
            r4 - med4,
            r4 - btc4,
            common(med1),
            common(med4),
            common((r1 > 0).mean()),
            common(voltop[1] - voltop[0]),
            common(btc4),
            common(ok),
            common(((tick + 36) % DAY) // 12),
            common(((tick + 36) // DAY + 3) % 7 >= 5),
        )
    )
    if x.shape != (len(ids), len(FIELDS)) or not np.isfinite(x).all():
        raise ValueError("bad predictors")
    return Context(tick, names, ids, price, turnover, x, meta)

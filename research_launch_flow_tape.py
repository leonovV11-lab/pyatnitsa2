"""Causal trade imbalances. Signed notional and counts require a separate
verified OKX public tape, never a guess based on candle direction.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_features import FACTORS, STEP
from research_launch_day_input import _root
from research_launch_flow_history import Panel
from research_launch_holdout_data import _file
from research_launch_okx_source import sha

MARKETS = ("BTC", "ETH")
FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "volume_base",
    "volume_quote",
    "buy_usdt",
    "sell_usdt",
    "count",
    "buy_count",
)
FLOW = (
    "btc_money_30m",
    "btc_money_6h",
    "btc_count_30m",
    "eth_money_30m",
    "eth_money_6h",
    "eth_count_30m",
    "flow_times_relative",
    "flow_times_surge",
)


@dataclass(frozen=True)
class Tape:
    first: int
    rows: np.ndarray
    digest: str


def validate(ticks: np.ndarray, rows: np.ndarray, valid: np.ndarray):
    n = len(rows)
    if (
        not n
        or rows.shape != (n, 10)
        or rows.dtype != np.float64
        or valid.shape != (n,)
        or valid.dtype != np.bool_
        or ticks.shape != (n,)
        or ticks.dtype != np.int64
        or np.any(np.diff(ticks) != 1)
        or not np.isnan(rows[~valid]).all()
    ):
        raise ValueError("invalid or ambiguous tape intervals")
    r = rows[valid]
    o, h, low, close, qty, quote, buy, sell, count, up = r.T
    eps = np.spacing(quote) * 8
    if (
        not np.isfinite(r).all()
        or (r[:, :6] <= 0).any()
        or (r[:, 6:] < 0).any()
        or (low > np.minimum(o, close)).any()
        or (h < np.maximum(o, close)).any()
        or (qty * low > quote + eps).any()
        or (qty * h < quote - eps).any()
        or (abs(quote - buy - sell) > eps).any()
        or (count < 1).any()
        or (up > count).any()
        or (np.floor(r[:, 8:]) != r[:, 8:]).any()
        or ((buy > 0) != (up > 0)).any()
        or ((sell > 0) != (count > up)).any()
    ):
        raise ValueError("tape price, size or side interval failed verification")


def load_one(p: Path, pin: str):
    body = _read(_file(_root(p.parent, p.name)), 15_000_000)
    if sha(body) != pin:
        raise ValueError("modified OKX tape")
    with np.load(io.BytesIO(body), allow_pickle=False) as z:
        if (
            set(z.files) != {"tick", "rows", "columns", "valid", "reason", *FIELDS}
            or tuple(z["columns"]) != FIELDS
        ):
            raise ValueError("unrecognized tape format")
        ticks, rows, valid = z["tick"], z["rows"], z["valid"]
        validate(ticks, rows, valid)
        if not np.array_equal(z["reason"] == 0, valid):
            raise ValueError("invalid coverage flag")
        for j, k in enumerate(FIELDS):
            col = rows[:, j] if j < 8 else np.where(valid, rows[:, j], -1)
            if not np.array_equal(col, z[k], equal_nan=True):
                raise ValueError("column disagreement")
    return ticks, rows


def load(folder: Path, pin: str):
    raw = _read(_file(_root(folder, "report.json")), 3_000_000)
    if sha(raw) != pin:
        raise ValueError("changed order-flow archive receipt")
    doc = json.loads(raw, object_pairs_hook=_object)
    data = []
    axis = None
    for coin in MARKETS:
        path = _root(folder, coin + "-USDT-5m.npz")
        ticks, rows = load_one(path, doc["output_sha256"][path.name])
        if axis is not None and not np.array_equal(ticks, axis):
            raise ValueError("BTC and ETH have different clocks")
        axis = ticks
        data.append(rows)
    if axis is None or set(doc["symbols"]) != {c + "-USDT" for c in MARKETS}:
        raise ValueError("missing market")
    values = np.stack(data, axis=1)
    values.setflags(write=False)
    return Tape(int(axis[0]), values, pin)


def sync(rows: np.ndarray, ohlcv: np.ndarray):
    """Mask any material discrepancy. Nothing is replaced using later data."""
    if rows.shape != (len(ohlcv), 10) or ohlcv.shape != (len(rows), 6):
        raise ValueError("shape mismatch in flow archive")
    main = rows[:, :6]
    common = np.asarray(
        np.isfinite(main).all(1) & np.isfinite(ohlcv).all(1), dtype=bool
    )
    same = np.equal(main, ohlcv).all(1) & common
    tolerance = 8 * np.spacing(
        np.where(common[:, None], np.maximum(abs(main), abs(ohlcv)), 1.0)
    )
    near = (abs(main - ohlcv) <= tolerance).all(1) & common
    out = rows[:, 5:].copy()
    out[~near] = np.nan
    return out, {
        "same": int(same.sum()),
        "rounding": int((near & ~same).sum()),
        "changed": int((common & ~near).sum()),
        "unavailable": int((~common).sum()),
        "trades": int(rows[near, 8].sum()),
    }


def align(tape: Tape, panel: Panel, *, initial: bool):
    n = len(panel.raw)
    warm = panel.stop - n
    a = warm - tape.first
    if a < 0 or a + n > len(tape.rows):
        raise ValueError("missing signed data range")
    aligned = []
    diag = {}
    offset = 0 if initial else panel.start - warm
    for j, name in enumerate(MARKETS):
        x = tape.rows[a : a + n, j]
        y = panel.raw[:, panel.names.index(name), :6]
        mat, detail = sync(x, y)
        if offset:
            _, detail = sync(x[offset:], y[offset:])
        aligned.append(mat)
        diag[name] = detail
    return np.stack(aligned, axis=1), diag


def exposure(tape: np.ndarray, offset: int):
    """Decision at offset. At t, consume [t-73,t-1) and ignore t-1 onwards."""
    if tape.shape != (len(tape), 2, 5) or not 73 <= offset <= len(tape):
        raise ValueError("short flow window")
    period = tape[offset - 73 : offset - 1]
    if not np.isfinite(period).all():
        return np.full(6, np.nan)
    last = period[-STEP:].sum(0)
    long = period.sum(0)
    if np.any(last[:, [0, 3]] <= 0) or np.any(long[:, 0] <= 0):
        return np.full(6, np.nan)

    def imbalance(v):
        return (v[:, 1] - v[:, 2]) / v[:, 0]

    f = np.column_stack(
        (imbalance(last), imbalance(long), 2 * last[:, 4] / last[:, 3] - 1)
    )
    return np.clip(f.ravel(), -1.0, 1.0)


def augment(x: np.ndarray, features: np.ndarray):
    if (
        x.shape != (len(x), len(FACTORS))
        or features.shape != (6,)
        or not np.isfinite(features).all()
        or np.any(abs(features) > 1)
    ):
        raise ValueError("invalid taker-side features")
    average = (features[0] + features[3]) / 2
    interaction = average * np.clip(x[:, [0, 4]], -2, 2)
    return np.column_stack([x, np.broadcast_to(features, (len(x), 6)), interaction])

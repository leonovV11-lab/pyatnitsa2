"""Restore delisted instruments from pinned OKX trade aggregates.

A missing print is not proof of a flat price. No gaps or empty intervals are
filled. The official trades, duplicate treatment and scripts are in the
research package. These rows are deliberately distinguished from candles.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from research_crossspot_data import _read
from research_launch_day_input import _root
from research_launch_holdout_data import _file
from research_launch_okx_source import (
    FIAT,
    RANGES,
    TICK_MS,
    first_tick,
    instruments,
    sha,
)

RVN_Q = "9d2b47de5d2cd026e83ded04bcbba08f89283cb78a1d664ee54b1ef9933364f7"


def symbols(label: str):
    if label not in RANGES:
        raise ValueError("unregistered clock")
    begin, stop = RANGES[label]
    return {
        k: i
        for k, i in instruments().items()
        if k not in FIAT
        and i.category == "1"
        and first_tick(i, label) < stop
        and (not i.expiration or i.expiration > begin * TICK_MS)
    }


def check_rows(tick: np.ndarray, rows: np.ndarray, first: int, end: int):
    if (
        end <= first
        or rows.shape != (end - first, 7)
        or tick.dtype != np.int64
        or rows.dtype != np.float64
        or not np.array_equal(tick, np.arange(first, end))
    ):
        raise ValueError("incomplete spot tape")
    present = ~np.isnan(rows).all(1)
    x = rows[present]
    if not np.isfinite(x).all() or (x <= 0.0).any() or not (x[:, 6] == 1.0).all():
        raise ValueError("invalid active trade bars")
    o, h, low, close, qty, cash, _ = x.T
    e = 1e-8 + np.spacing(cash) * 8
    if (
        np.any(h < np.maximum(o, close))
        or np.any(low > np.minimum(o, close))
        or np.any(cash < low * qty - e)
        or np.any(cash > h * qty + e)
    ):
        raise ValueError("inconsistent trade aggregation")
    return int(present.sum())


def restore(path: Path, digest: str, first: int, end: int):
    data = _read(_file(_root(path.parent, path.name)), 4_000_000)
    if sha(data) != digest:
        raise ValueError("trade archive digest changed")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        if sorted(z.files) != ["rows", "tick"]:
            raise ValueError("unsupported trade file")
        rows = z["rows"]
        check_rows(z["tick"], rows, first, end)
        return rows


def add_quarter(
    root: Path, cube: np.ndarray, items: dict, counts: dict, warm: int, end: int
):
    first = RANGES["Q9"][0]
    if end != RANGES["Q12"][1] or not first <= warm < end or len(cube) != end - warm:
        raise ValueError("invalid quarter extension")
    target = tuple(items).index("RVN")
    blank = cube[:, target]
    if not np.isnan(blank).all():
        raise ValueError("refusing to replace an existing price")
    path = _root(_root(root, "rvn"), "RVN-USDT-5m.npz")
    z = restore(path, RVN_Q, first, end)
    if int(np.isfinite(z[:, 3]).sum()) != 35022:
        raise ValueError("RVN bar count")
    blank[:] = z[warm - first :]
    n = int(np.isfinite(blank[:, 3]).sum())
    counts["RVN-USDT"] = {
        "rows": n,
        "expected": end - warm,
        "packets": {"trade_history": {"usable": n, "sha256": RVN_Q}},
        "source": "OKX public trades, derived OHLCV",
    }

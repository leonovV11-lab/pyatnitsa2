"""Offline international market context aligned to UTC decision seconds.

FRED dates are observation labels. Their modelled availability starts at
00:00 UTC after the stated calendar delay. OFR supplies a separate T+5
scenario in milliseconds. Neither source reconstructs historical vintages.
Price changes are fractional returns. Yield and spread changes and the
10y–2y slope are in percentage points. All cutoffs include equality.
"""

from __future__ import annotations

import csv
import hashlib
from datetime import date
from io import StringIO
from pathlib import Path

import numpy as np

from research_crossspot_data import _read
from research_launch_data import _read_json, _safe

DAY_MS = 86_400_000
STALE_MS = 7 * DAY_MS
EPOCH = date(1970, 1, 1)
# Fixed order: public identifier, feature stem, calendar delay, relative change.
SERIES = (
    ("NASDAQCOM", "nasdaq", 3, True),
    ("VIXCLS", "vix", 3, True),
    ("VXNCLS", "vxn", 3, True),
    ("GVZCLS", "gvz", 3, True),
    ("OVXCLS", "ovx", 3, True),
    ("DCOILWTICO", "wti", 7, True),
    ("DTWEXBGS", "dollar", 10, True),
    ("DGS2", "dgs2", 3, False),
    ("DGS10", "dgs10", 3, False),
    ("BAMLH0A0HYM2", "hy_spread", 3, False),
)


def _midnight(label: str) -> int:
    day = date.fromisoformat(label)
    if day.isoformat() != label:
        raise ValueError("Expected an ISO observation date")
    return (day - EPOCH).days * DAY_MS


def _number(raw: str) -> float:
    value = float(raw) if raw.strip() not in ("", ".") else np.nan
    return value if np.isfinite(value) else np.nan


def _fred(folder: Path, meta: dict, code: str, lag: int, relative: bool):
    path = _safe(folder / f"{code}.csv")
    if code not in meta and not path.exists():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    data = _read(path, 1_000_000)
    info = meta.get(code)
    if (
        not isinstance(info, dict)
        or hashlib.sha256(data).hexdigest() != info.get("sha256")
        or type(info.get("observations")) is not int
    ):
        raise ValueError(f"Unverified FRED snapshot for {code}")
    reader = csv.reader(StringIO(data.decode("utf-8-sig")), strict=True)
    if next(reader, None) != ["observation_date", code]:
        raise ValueError(f"Unexpected FRED header for {code}")
    stamps, values = [], []
    previous = None
    count = 0
    for label, raw in reader:
        count += 1
        stamp = _midnight(label) + lag * DAY_MS
        if previous is not None and stamp <= previous:
            raise ValueError(f"Duplicate or unsorted FRED dates for {code}")
        previous = stamp
        value = _number(raw)
        if np.isfinite(value) and (not relative or value > 0):
            stamps.append(stamp)
            values.append(value)
    if count != info["observations"]:
        raise ValueError(f"Wrong FRED row count for {code}")
    return np.asarray(stamps, dtype=np.int64), np.asarray(values, dtype=np.float64)


def _asof(times: np.ndarray, stamps: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Use the latest released row, expiring it after seven calendar days."""
    result = np.full(len(times), np.nan)
    if len(stamps):
        i = np.searchsorted(stamps, times, side="right") - 1
        valid = (i >= 0) & (times - stamps[i.clip(min=0)] < STALE_MS)
        result[valid] = values[i[valid]]
    return result


def _changes(stamps: np.ndarray, values: np.ndarray, n: int, relative: bool):
    """Skip blank dates, but never compare across a week-long data outage."""
    change = np.full(len(values), np.nan)
    if len(values) > n:
        segment = np.cumsum(np.diff(stamps, prepend=stamps[0]) >= STALE_MS)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            delta = (
                values[n:] / values[:-n] - 1 if relative else values[n:] - values[:-n]
            )
        same = segment[n:] == segment[:-n]
        change[n:] = np.where(same & np.isfinite(delta), delta, np.nan)
    return change


def _ofr(root: Path, times: np.ndarray):
    path = _safe(root / "macro_explore") / "ofr_lag_scenarios.csv"
    if not _safe(path).exists():
        return np.full(len(times), np.nan), np.full(len(times), np.nan)
    data = _read(path, 1_000_000)
    rows = csv.DictReader(StringIO(data.decode("utf-8-sig")), strict=True)
    required = {
        "observation_date",
        "scenario_t5_ms",
        "ofr_fsi",
        "change_5_observations",
    }
    fields = rows.fieldnames or []
    if len(set(fields)) != len(fields) or not required.issubset(fields):
        raise ValueError("Unexpected OFR schema")
    observed, published, levels, changes = [], [], [], []
    resume = 0
    for row in rows:
        if None in row or any(row[f] is None for f in required):
            raise ValueError("Incomplete OFR row")
        day = _midnight(row["observation_date"])
        stamp = int(row["scenario_t5_ms"])
        if not day + 5 * DAY_MS <= stamp < 253402300800000 or (
            published and (stamp <= published[-1] or day <= observed[-1])
        ):
            raise ValueError("Invalid OFR observation or release order")
        i = len(published)
        if published and (
            day - observed[-1] >= STALE_MS or stamp - published[-1] >= STALE_MS
        ):
            resume = i + 5
        observed.append(day)
        published.append(stamp)
        level = _number(row["ofr_fsi"])
        if not np.isfinite(level):
            resume = i + 6
        levels.append(level)
        # The supplied change includes its own August warm-up history.
        changes.append(_number(row["change_5_observations"]) if i >= resume else np.nan)
    stamps = np.asarray(published, dtype=np.int64)
    return _asof(times, stamps, np.asarray(levels)), _asof(
        times, stamps, np.asarray(changes)
    )


def build(root: Path, times: np.ndarray) -> dict[str, np.ndarray]:
    """Return a stable set of float64 columns at strictly increasing Unix seconds."""
    seconds = np.asarray(times)
    if (
        seconds.ndim != 1
        or seconds.dtype.kind not in "iuf"
        or not np.isfinite(seconds).all()
        or np.any(seconds < 0)
        or np.any(seconds >= 253402300800)
        or np.any(seconds != np.trunc(seconds))
        or np.any(seconds[1:] <= seconds[:-1])
    ):
        raise ValueError("Expected increasing UTC Unix seconds")
    query = seconds.astype(np.int64) * 1000
    folder = _safe(_safe(root) / "world")
    manifest = _safe(folder / "charts.json")
    meta = _read_json(manifest) if manifest.exists() else {}
    if not isinstance(meta, dict):
        raise TypeError("Expected a FRED manifest object")
    result = {}
    yields = {}
    for code, name, lag, relative in SERIES:
        stamps, values = _fred(folder, meta, code, lag, relative)
        if code in ("DGS2", "DGS10"):
            yields[code] = stamps, values
        kind = "return" if relative else "change"
        for n in (1, 5):
            delta = _changes(stamps, values, n, relative)
            result[f"{name}_{kind}_{n}"] = _asof(query, stamps, delta)

    # Both tenors have the same delay. Join before aligning to avoid mixing dates.
    t2, y2 = yields["DGS2"]
    t10, y10 = yields["DGS10"]
    dates, i2, i10 = np.intersect1d(t2, t10, assume_unique=True, return_indices=True)
    with np.errstate(over="ignore"):
        slope = y10[i10] - y2[i2]
    slope[~np.isfinite(slope)] = np.nan
    result["curve_10y_2y"] = _asof(query, dates, slope)
    result["ofr_level"], result["ofr_change_5"] = _ofr(root, query)
    return result

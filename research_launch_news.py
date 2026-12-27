"""Point-in-time event features for V8 from local public-source snapshots.

Market returns are never read. The exchange clock follows events_4h exactly:
an order at t sees announcements with model_after in [t - horizon, t).
Macro releases use their separately supplied inclusive availability clock.
"""

from __future__ import annotations

import csv
import gzip
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np

from research_crossspot_data import _read
from research_launch_data import _safe

_HOUR = 3_600_000
_DAY = 24 * _HOUR
_START = 1_725_148_800_000  # 2024-09-01 UTC
_STOP = 1_796_083_200_000  # 2026-12-01 UTC
_GLOBAL = (
    "bybit_4h",
    "bybit_24h",
    "bybit_list_24h",
    "bybit_delist_24h",
    "bybit_operational_24h",
    "okx_4h",
    "okx_24h",
    "okx_list_24h",
    "okx_delist_24h",
    "okx_operational_24h",
    "fed_24h",
    "fed_minutes_24h",
    "fomc_24h",
    "fomc_direction_24h",
    "ecb_24h",
    "ecb_direction_24h",
    "fng",
)
_METRICS = {
    "CPI": ("cpi_sa_pct_1m", "cpi_sa_pct_2m"),
    "NFP": ("nfp_change_jobs",),
    "FOMC": ("target_change_bp",),
}
_CATEGORY = {
    "new_crypto": "listings_24h",
    "announcements-new-listings": "listings_24h",
    "delistings": "delistings_24h",
    "announcements-delistings": "delistings_24h",
}


def _rows(path: Path):
    data = _read(_safe(path), 1_000_000)
    if path.suffix == ".gz":
        with gzip.GzipFile(fileobj=BytesIO(data), mode="rb") as stream:
            data = stream.read(8_000_001)
        if len(data) > 8_000_000:
            raise ValueError("Oversized event table")
    rows = csv.DictReader(StringIO(data.decode("utf-8-sig")), strict=True)
    fields = rows.fieldnames or []
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("Missing or ambiguous event header")
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("Malformed event record")
        yield row


def _ms(text: str) -> int:
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError("Timestamp without timezone")
    return round(value.timestamp() * 1000)


def _clock(times: np.ndarray) -> np.ndarray:
    times = np.asarray(times)
    if (
        times.ndim != 1
        or times.dtype.kind not in "iuf"
        or not np.isfinite(times).all()
        or np.any(times != np.trunc(times))
        or np.any(times[1:] <= times[:-1])
        or np.any((times < 0) | (times >= 253_402_300_800))
    ):
        raise ValueError("Expected strictly increasing Unix seconds")
    return times.astype(np.int64) * 1000


def _snapshots(
    path: Path, clock: np.ndarray, fields: tuple[str, ...]
) -> dict[str, np.ndarray]:
    result = {k: np.full(len(clock), np.nan) for k in fields}
    requested = {int(t): j for j, t in enumerate(clock)}
    seen = set()
    for row in _rows(path):
        tick = _ms(row["decision_utc"])
        if tick not in requested:
            continue
        if tick in seen:
            raise ValueError("Duplicate news snapshot")
        seen.add(tick)
        for key in fields:
            if row.get(key):
                result[key][requested[tick]] = float(row[key])
    return result


def _macro(
    folder: Path, clock: np.ndarray, start_ms: int, stop_ms: int
) -> dict[str, np.ndarray]:
    if start_ms >= stop_ms:
        raise ValueError("Empty macro calendar interval")
    result = {}
    for event, metrics in _METRICS.items():
        result[event.lower() + "_released_24h"] = np.zeros(len(clock))
        result[event.lower() + "_announced_24h"] = np.zeros(len(clock))
        for metric in metrics:
            result[metric] = np.full(len(clock), np.nan)

    # Join on the actual release, never on the reference month or planned date.
    headlines = {}
    for row in _rows(folder / "archived_headlines.csv"):
        event, metric = row["event"], row["metric"]
        key = (event, _ms(row["release_utc"]))
        if metric not in _METRICS[event] or key in headlines:
            raise ValueError("Unexpected or duplicate release metric")
        headlines[key] = (metric, float(row["archived_value"] or "nan"))
    seen = set()
    for row in _rows(folder / "releases.csv"):
        event = row["event"]
        published = int(row["release_ms"])
        visible = int(row["visible_after_ms"])
        key = (event, published)
        if (
            key in seen
            or published != _ms(row["release_utc"])
            or visible < published + 300_000
        ):
            raise ValueError("Invalid or duplicate release")
        seen.add(key)
        lo, hi = clock.searchsorted([visible, visible + _DAY])
        result[event.lower() + "_released_24h"][lo:hi] += 1
        if key in headlines:
            metric, value = headlines[key]
            result[metric][lo:hi] = value

    # A subsequently moved or cancelled announcement stays in its original window.
    for row in _rows(folder / "announced.csv"):
        known, due = int(row["known_after_ms"]), int(row["scheduled_ms"])
        lo, hi = clock.searchsorted([max(known, due - _DAY), due])
        result[row["event"].lower() + "_announced_24h"][lo:hi] += 1
    for key, values in result.items():
        if key.endswith("_announced_24h"):
            values[(clock < start_ms) | (clock + _DAY >= stop_ms)] = np.nan
        elif key.endswith("_released_24h"):
            values[(clock < start_ms + _DAY + 300_000) | (clock >= stop_ms)] = np.nan
        else:
            values[(clock < start_ms) | (clock >= stop_ms)] = np.nan
    return result


def _mentions(folder, clock, names, snapshots):
    symbols = {symbol: j for j, symbol in enumerate(names)}
    if len(symbols) != len(names):
        raise ValueError("Duplicate instrument")
    out = {
        k: np.zeros((len(clock), len(names)), np.float32)
        for k in ("mentions_4h", "mentions_24h", "listings_24h", "delistings_24h")
    }
    for source in ("bybit", "okx"):
        for row in _rows(folder / (source + "_events.csv.gz")):
            if not row["usdt_base_hint"]:
                continue
            visible = _ms(row["model_after_utc"])
            if visible < _ms(row["published_utc"]) + 900_000:
                raise ValueError("Insufficient exchange publication delay")
            lo, mid, hi = clock.searchsorted(
                [visible, visible + 4 * _HOUR, visible + _DAY], side="right"
            )
            if lo == hi:
                continue
            category = _CATEGORY.get(row["category"])
            for base in set(row["usdt_base_hint"].split()):
                col = symbols.get(base + "USDT")
                if col is not None:
                    out["mentions_4h"][lo:mid, col] += 1
                    out["mentions_24h"][lo:hi, col] += 1
                    if category:
                        out[category][lo:hi, col] += 1
    for key, values in out.items():
        window = "4h" if key == "mentions_4h" else "24h"
        known = np.isfinite(snapshots["bybit_" + window]) & np.isfinite(
            snapshots["okx_" + window]
        )
        values[~known] = np.nan
    return out


def build(
    root: Path,
    times: np.ndarray,
    names: tuple[str, ...],
    *,
    macro_start_ms: int = _START,
    macro_stop_ms: int = _STOP,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Use decision seconds and the macro archive's half-open UTC millisecond range."""
    clock = _clock(times)
    folder = _safe(_safe(root) / "news_explore")
    global_values = _snapshots(folder / "events_4h.csv.gz", clock, _GLOBAL)
    global_values.update(
        _macro(_safe(root / "macro_explore"), clock, macro_start_ms, macro_stop_ms)
    )
    return global_values, _mentions(folder, clock, names, global_values)


def gdelt(root: Path, times: np.ndarray) -> dict[str, np.ndarray]:
    """Optional daily topic shares and weekly GPR vintages, outside the main model."""
    clock = _clock(times)
    result = {}
    folder = _safe(_safe(root) / "news_explore")
    for path in sorted(folder.glob("gdelt_*.csv")):
        name = path.stem.removeprefix("gdelt_")
        share, norm = np.full(len(clock), np.nan), np.full(len(clock), np.nan)
        for row in _rows(path):
            visible = _ms(row["model_after_utc"])
            date = _ms(row["date_utc"] + "T00:00:00Z")
            if visible < date + 2 * _DAY:
                raise ValueError("Insufficient topic publication delay")
            count, total = int(row["count"]), int(row["norm"])
            if total > 0:
                lo, hi = clock.searchsorted([visible, visible + _DAY])
                share[lo:hi], norm[lo:hi] = count / total, total
        result[name + "_share"] = share
        result[name + "_norm"] = norm
    path = _safe(folder / "gpr_4h.csv.gz")
    if path.exists():
        rows = _snapshots(path, clock, ("gpr_7", "act_7", "threat_7", "age_h"))
        age = rows["age_h"]
        if np.any((age < 0) | (age > 240)):
            raise ValueError("Future or expired GPR edition")
        for key, values in rows.items():
            values[~np.isfinite(age)] = np.nan
            result[key if key == "gpr_7" else "gpr_" + key] = values
    return result

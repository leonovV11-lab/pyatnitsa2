"""Read the pinned public funding capture offline and align settled rates to decisions.

The SHA-256 values identify the local capture. They are not exchange signatures.
Each symbol is checked in full before it is yielded, including empty histories.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np

import research_crossspot_data as spot

SNAPSHOT = (
    "708627a787c1fdd607d4029a61cc7250e063909d6a7166086629e868483469aa",
    708,
    2675,
    2_207_438,
)
START = 1_567_296_000_000
END = 1_795_996_800_000
LIMIT = 1000
QUERY = ("https://fapi.binance.com/fapi/v1/fundingRate", START, END, LIMIT)
NUMBER = re.compile(r"[0-9]{1,20}(?:\.[0-9]{1,12})?")
HOUR_MS = 3_600_000
MAX_GAP = 9 * HOUR_MS
UNIT = 10**12
COLUMNS = ("rate", "sum24", "sum7", "mark", "age_h")


def _page(data: bytes, symbol: str, cursor: int):
    rows = json.loads(data, object_pairs_hook=spot._object)
    if (
        isinstance(rows, dict)
        and type(rows.get("code")) is int
        and rows["code"] == -1121
        and cursor == START
    ):
        return [], 0, "unsupported"
    if not isinstance(rows, list) or len(rows) > LIMIT:
        raise ValueError(f"Invalid funding page for {symbol}")
    previous = cursor - 1
    events = []
    for row in rows:
        if not isinstance(row, dict) or row.get("symbol") != symbol:
            raise ValueError(f"Wrong funding symbol for {symbol}")
        stamp = row.get("fundingTime")
        if type(stamp) is not int or not cursor <= stamp < END or stamp < previous:
            raise ValueError(f"Invalid funding clock for {symbol}")
        previous = stamp
        kind = row.get("rateType", "Regular")
        if kind == "Special":
            continue
        if kind != "Regular" or (events and events[-1][0] >= stamp):
            raise ValueError(f"Unexpected or duplicate funding payment for {symbol}")
        value = row.get("fundingRate")
        price = row.get("markPrice")
        if (
            not isinstance(value, str)
            or not NUMBER.fullmatch(value.removeprefix("-"))
            or abs(float(value)) >= 1
            or (
                price not in (None, "")
                and (not isinstance(price, str) or not NUMBER.fullmatch(price))
            )
        ):
            raise ValueError(f"Invalid funding rate or mark for {symbol}")
        mark = float(price) if price else 0.0
        events.append((stamp, float(value), mark or np.nan))

    # A trailing Special may precede a Regular at the same millisecond. Replay
    # that timestamp only if its ordinary payment has not already appeared.
    nxt = 0
    if len(rows) == LIMIT:
        nxt = previous + int(bool(events) and events[-1][0] == previous)
        if nxt <= cursor:
            raise ValueError(f"Nonadvancing funding page for {symbol}")
    return events, nxt, "empty" if not rows and cursor == START else "complete"


def _history(raw: Path, symbol: str, info: dict):
    hashes = dict(info["hashes"])
    prefix = hashlib.sha256(symbol.encode()).hexdigest()[:18]
    count = info["count"]
    if type(count) is not int or not 0 <= count <= LIMIT * len(hashes):
        raise ValueError(f"Invalid funding count for {symbol}")
    times = np.empty(count, dtype=np.int64)
    rates = np.empty(count, dtype=np.float64)
    marks = np.empty_like(rates)
    cursor, used = START, 0
    status = ""
    while cursor:
        path = raw / f"{prefix}-{cursor}.json"
        expected = hashes.pop(path.name, None)
        if expected is None:
            raise ValueError(f"Missing funding cursor for {symbol}")
        data = spot._read(path, 680_000)
        sha = hashlib.sha256(data).hexdigest()
        if (
            sha != expected
            or spot._read(path.with_suffix(".sha256"), 64) != sha.encode()
        ):
            raise ValueError(f"Changed funding page for {symbol}")
        events, cursor, status = _page(data, symbol, cursor)
        for stamp, rate, mark in events:
            if used >= count or (used and times[used - 1] >= stamp):
                raise ValueError(f"Extra or unordered funding event for {symbol}")
            times[used], rates[used], marks[used] = stamp, rate, mark
            used += 1
    if hashes or status != info["status"] or used != count:
        raise ValueError(f"Funding summary mismatch for {symbol}")
    return times, rates, marks


def load_events(
    folder: Path,
) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Yield exact USDT identifiers, UTC milliseconds, fractional rates and marks."""
    raw = folder / "raw"
    if folder.drive.startswith("\\\\") or any(
        p.is_symlink() or p.is_junction() for p in (*raw.absolute().parents, raw)
    ):
        raise ValueError("Expected a local funding directory")
    data = spot._read(folder / "verified.json", 500_000)
    pin, symbols, pages, count = SNAPSHOT
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("Changed funding manifest")
    if spot._read(raw / "request.json", 512) != json.dumps(QUERY).encode("ascii"):
        raise ValueError("Changed funding query")
    index = json.loads(data, object_pairs_hook=spot._object)
    if (
        not isinstance(index, dict)
        or len(index) != symbols
        or sum(len(d["hashes"]) for d in index.values()) != pages
        or sum(d["count"] for d in index.values()) != count
    ):
        raise ValueError("Incomplete funding manifest")
    for symbol, info in index.items():
        if (
            not symbol.isalnum()
            or not symbol.endswith("USDT")
            or not 4 < len(symbol) < 45
        ):
            raise ValueError("Invalid funding symbol")
        yield symbol, *_history(raw, symbol, info)


def sample(
    t_ms: np.ndarray,
    rates: np.ndarray,
    marks: np.ndarray,
    decision_seconds: np.ndarray,
) -> np.ndarray:
    """Sample [cut - window, cut) with a 15 minute delay and 9 hour gap limit.

    Windows are tested independently. Age is measured from the decision itself.
    A missing last mark stays missing, even when an earlier price is available.
    """
    if (
        t_ms.ndim != 1
        or decision_seconds.ndim != 1
        or t_ms.dtype.kind not in "iu"
        or decision_seconds.dtype.kind not in "iu"
        or rates.shape != t_ms.shape
        or marks.shape != t_ms.shape
        or rates.dtype.kind not in "iuf"
        or marks.dtype.kind not in "iuf"
        or np.any(t_ms[1:] <= t_ms[:-1])
        or np.any(t_ms < 0)
        or np.any(t_ms > np.iinfo(np.int64).max)
        or np.any(decision_seconds < 0)
        or np.any(decision_seconds > np.iinfo(np.int64).max // 1000)
        or not np.isfinite(rates).all()
        or np.any(rates <= -1)
        or np.any(rates >= 1)
        or np.isinf(marks).any()
        or np.any(marks <= 0)
    ):
        raise ValueError("Invalid funding series or decision clock")
    out = np.full((len(decision_seconds), len(COLUMNS)), np.nan)
    t = t_ms.astype(np.int64, copy=False)
    decision = decision_seconds.astype(np.int64, copy=False) * 1000
    cut = decision - 900_000
    right = np.searchsorted(t, cut, side="left")
    rows = np.flatnonzero(right > 0)
    rows = rows[cut[rows] - t[right[rows] - 1] <= MAX_GAP]
    if not rows.size:
        return out
    end = right[rows]
    last = end - 1
    out[rows, 0] = rates[last]
    out[rows, 3] = marks[last]
    out[rows, 4] = (decision[rows] - t[last]) / HOUR_MS

    # Captured decimal rates sum exactly in fixed-point units. Keep a separate
    # remainder for callers with binary values such as float32 rate arrays.
    values = rates.astype(np.float64, copy=False)
    units = np.rint(values * UNIT).astype(np.int64)
    prefix = np.r_[0, np.cumsum(units)]
    remainder = np.r_[0, np.cumsum(values - units / UNIT)]
    gaps = np.r_[0, np.cumsum(np.diff(t) > MAX_GAP)]
    for column, hours in ((1, 24), (2, 168)):
        begin = cut[rows] - hours * HOUR_MS
        first = np.searchsorted(t, begin, side="left")
        # A fresh last observation is inside both windows. Its right gap was
        # checked above. Check the left edge and every intervening interval.
        ok = (t[first] - begin <= MAX_GAP) & (gaps[first] == gaps[last])
        left, right = first[ok], end[ok]
        out[rows[ok], column] = (prefix[right] - prefix[left]) / UNIT + (
            remainder[right] - remainder[left]
        )
    return out

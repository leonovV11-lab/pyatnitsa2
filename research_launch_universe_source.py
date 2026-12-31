"""Strict reader for the public historical OKX all-spot minute archives.

Input stays local. Only full bars with five confirmed minutes are available.
No current-market membership test is applied, including to delisted assets.
"""

from __future__ import annotations

import csv
import hashlib
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pandas as pd

from research_launch_adaptive_verify import require
from research_launch_day_study import file_hash
from research_launch_holdout_data import _file

HEADER = b"instrument_name,open,high,low,close,vol,vol_ccy,vol_quote,open_time,confirm"
COLS = HEADER.decode().split(",")
FIRST = date(2025, 6, 1)
LAST = date(2026, 7, 1)
MINUTE_MS = 60_000
DAY_MS = 1440 * MINUTE_MS
MAX_ARCHIVE = 60_000_000
MAX_DAY = 420_000_000
CATALOGUE = "c90e36e412fdbdd62d2f59b3e336cc69de7e3931b821a575bcb87c6420c72a95"


# Exchange-confirmed flat OHLC and incompatible quote/base volumes. Both
# observations recur in the official 1m API. Never repair from 5m prices.
# An exception matches only the full observed tuple in the pinned ZIP.
QUARANTINE = {
    "2026-05-21": (
        "MEGA-USDT",
        (0.0849,) * 4 + (313.08, 26.567969, 26.567969, 1779330120000, 1),
    ),
    "2026-06-29": (
        "AVNT-USDT",
        (0.0934,) * 4 + (3562.886, 332.9160678, 332.9160678, 1782705660000, 1),
    ),
}


def dates():
    return tuple(
        (FIRST + timedelta(days=j)).isoformat() for j in range((LAST - FIRST).days + 1)
    )


def begin_ms(tag: str):
    d = date.fromisoformat(tag)
    require(d.isoformat() == tag, "invalid archive date")
    return (d - date(1970, 1, 1)).days * DAY_MS - 8 * 3600000


def validate_frame(values: np.ndarray, tag: str):
    o, h, l, c, v, q, q2, ts, confirm = values.T
    tol = 1e-8 + 8 * np.spacing(q)
    valid = (
        np.isfinite(values).all(axis=1)
        & (l > 0)
        & (l <= np.minimum(o, c))
        & (h >= np.maximum(o, c))
        & (v >= 0)
        & (q >= 0)
        & (q == q2)
        & ((v == 0) == (q == 0))
        & (q >= v * l - tol)
        & (q <= v * h + tol)
        & (ts >= begin_ms(tag))
        & (ts < begin_ms(tag) + DAY_MS)
        & (ts % MINUTE_MS == 0)
        & np.isin(confirm, (0.0, 1.0))
    )
    if not valid.all():
        raise ValueError(f"{tag} invalid minute at row {np.flatnonzero(~valid)[0]}")


def parse(stream, tag: str, chunksize: int = 50000, *, traded: bool = True):
    start = begin_ms(tag)
    require(
        stream.readline(514).removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n") == HEADER,
        "unknown minute columns",
    )
    minutes = {}
    n = m = unconfirmed = quarantined = 0
    types: dict[str, Any] = {
        k: ("str" if not j else "float64") for j, k in enumerate(COLS)
    }
    # Our pinned pandas C engine supports round_trip. Some stubs omit it.
    options: dict[str, Any] = {"float_precision": "round_trip", "dtype": types}
    data = pd.read_csv(
        stream,
        header=None,
        names=COLS,
        na_filter=False,
        quoting=csv.QUOTE_NONE,
        skip_blank_lines=False,
        chunksize=chunksize,
        encoding="utf-8",
        engine="c",
        **options,
    )
    if isinstance(data, pd.DataFrame):
        raise TypeError("expected streamed chunks")
    with data as reader:
        for chunk in reader:
            require(isinstance(chunk.index, pd.RangeIndex), "shifted minute columns")
            n += len(chunk)
            require(n <= 4_000_000, "unexpected minute count")
            use = chunk.loc[chunk["instrument_name"].str.endswith("-USDT")]
            if use.empty:
                continue
            values = use[COLS[1:]].to_numpy(dtype=np.float64)
            status = values[:, 8]
            if tag in QUARANTINE:
                pair, sample = QUARANTINE[tag]
                omitted = (use["instrument_name"].to_numpy() == pair) & np.all(
                    values == np.asarray(sample), axis=1
                )
                validate_frame(values[~omitted], tag)
                quarantined += int(omitted.sum())
                # Sentinel preserves the duplicate check and original flag count.
                status = np.where(omitted, 2.0, status)
            else:
                validate_frame(values, tag)
            indexes = ((values[:, 7].astype(np.int64) - start) // MINUTE_MS).astype(int)
            m += len(values)
            unconfirmed += int(np.count_nonzero(values[:, 8] == 0))
            for symbol, by in use.groupby(
                "instrument_name", sort=False
            ).indices.items():
                name = str(symbol)
                if name not in minutes:
                    require(
                        len(minutes) < 1600
                        and re.fullmatch(r"[A-Z0-9]{1,30}-USDT", name),
                        "invalid instrument " + name[:40],
                    )
                    minutes[name] = np.full((1440, 7), np.nan)
                arr = minutes[name]
                slots = indexes[by]
                if (
                    len(np.unique(slots)) != len(slots)
                    or np.isfinite(arr[slots, 6]).any()
                ):
                    raise ValueError(f"{tag} duplicate minute in {name}")
                arr[slots, :6] = values[by, :6]
                arr[slots, 6] = status[by]
    require(m > 0, "no USDT instruments")
    names = tuple(sorted(minutes))
    bars = np.full((288, len(names), 6), np.nan)
    for j, k in enumerate(names):
        a = minutes.pop(k).reshape(288, 5, 7)
        ok = np.all(a[:, :, 6] == 1, axis=1)
        clean = a[ok]
        if not len(clean):
            continue
        # A confirmed minute without prints often carries a price from before
        # the interval. Do not let it invent the first fill or the extremes.
        # Keep a wholly inactive bar observable for calendar marks only.
        take = clean[:, :, 4] > 0
        if traded:
            take |= ~take.any(axis=1, keepdims=True)
        else:
            take[:] = True
        row = np.arange(len(clean))
        bars[ok, j, 0] = clean[row, take.argmax(axis=1), 0]
        bars[ok, j, 1] = np.max(clean[:, :, 1], where=take, initial=-np.inf, axis=1)
        bars[ok, j, 2] = np.min(clean[:, :, 2], where=take, initial=np.inf, axis=1)
        bars[ok, j, 3] = clean[row, 4 - take[:, ::-1].argmax(axis=1), 3]
        bars[ok, j, 4:6] = clean[:, :, 4:6].sum(axis=1)
    totals = {
        "spot_minutes": n,
        "minutes": m,
        "unconfirmed": unconfirmed,
        "names": len(names),
        "complete": int(np.isfinite(bars[:, :, 3]).sum()),
        "active": int((bars[:, :, 4] > 0).sum()),
        "absent": 1440 * len(names) - m,
    }
    if quarantined:
        totals["quarantined"] = quarantined
    return names, bars, totals


def read_archive(path: Path, tag: str, info: dict, *, traded: bool = True):
    f = _file(path)
    require(
        0 < f.stat().st_size == info["bytes"] <= MAX_ARCHIVE
        and file_hash(f) == info["sha256"],
        "unexpected ZIP size or pin",
    )
    name = f"allspot-candlesticks-{tag}.csv"
    with ZipFile(f) as z:
        require(z.namelist() == [name] and info["member"] == name, "foreign member")
        member = z.infolist()[0]
        require(
            0 < member.file_size == info["member_bytes"] <= MAX_DAY
            and member.compress_type in (ZIP_STORED, ZIP_DEFLATED)
            and not member.flag_bits & 1,
            "invalid CSV member",
        )
        with z.open(member) as stream:
            digest = hashlib.sha256()
            while block := stream.read(1048576):
                digest.update(block)
            require(
                digest.hexdigest() == info["member_sha256"],
                "changed CSV",
            )
        with z.open(member) as stream:
            return parse(stream, tag, traded=traded)

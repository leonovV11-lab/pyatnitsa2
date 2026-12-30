"""Public OKX prints used for V25 *execution*, after decisions are frozen.

The book only receives a verified aggregate for the current execution bar.
No full-day volume enters the simulation. Missing sources, discontinuities
and unknown historical aggressor flags cannot supply ordinary sell volume.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from dataclasses import dataclass
from decimal import Decimal, localcontext
from itertools import groupby
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_features import HOUR
from research_launch_adaptive_verify import require
from research_launch_day_input import _root
from research_launch_day_study import file_hash
from research_launch_holdout_data import _file
from research_launch_okx_fills import Grid, dec, floor_step, live
from research_launch_okx_source import TICK_MS, sha

SERIES = ("D", "T", "S24")
WINDOWS = "tick,asset,symbol,raw_rank,start_ms,stop_ms,date_utc8,status,count,first_id,last_id,reason"
PRINTS = "tick,asset,trade_id,ts_ms,side,price,size,source"
ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class Trade:
    uid: int
    ts: int
    side: str
    price: Decimal
    size: Decimal
    source: str


@dataclass(frozen=True)
class Fact:
    status: str
    bid: Decimal
    first: Decimal = ZERO
    below: Decimal = ZERO
    equal: Decimal = ZERO

    @property
    def covered(self):
        return self.status in ("ok", "empty")


def targets(z: dict, stop: int):
    ready = (z["raw_rank"] > 0) & (z["tick"] < stop - HOUR)
    return [
        (int(t), int(i), int(r))
        for t, i, r in zip(
            z["tick"][ready], z["asset"][ready], z["raw_rank"][ready], strict=True
        )
    ]


def limit(g: Grid, price: float, guard):
    if not live(guard):
        return ZERO
    cap = min(dec(price), dec(guard[3])) * Decimal(".9985")
    return g.tick * floor_step(cap, g.tick)


def validate(t: int, trades: list[Trade]):
    before = None
    start = (t + 1) * TICK_MS
    for x in trades:
        if (
            x.uid <= 0
            or not start <= x.ts < start + TICK_MS
            or x.side not in ("buy", "sell")
            or x.source not in ("", "0", "1")
            or (before and (x.uid != before.uid + 1 or x.ts < before.ts))
            or not all(
                v.is_finite() and 0 < v < 1_000_000_000_000 and v.adjusted() >= -32
                for v in (x.price, x.size)
            )
        ):
            raise ValueError("invalid or discontinuous print")
        before = x


def summarize(t: int, status: str, trades: list[Trade], bar: np.ndarray, bid: Decimal):
    if status not in ("ok", "empty", "missing", "doubtful") or bool(trades) != (
        status == "ok"
    ):
        raise ValueError("unexpected tape state")
    if status in ("missing", "doubtful"):
        return Fact(status, bid)
    if not np.isfinite(bar).all():
        return Fact("gap", bid)
    if status == "empty":
        if not (bar[4:] == 0).all():
            return Fact("mismatch", bid)
        return Fact("empty", bid)
    validate(t, trades)
    first = trades[0]
    with localcontext() as ctx:
        ctx.prec = 80
        volume = ZERO
        turnover = ZERO
        below = ZERO
        equal = ZERO
        high = low = first.price
        for x in trades:
            high = max(x.price, high)
            low = min(x.price, low)
            volume += x.size
            turnover += x.price * x.size
            if x.ts > first.ts and x.side == "sell" and x.source == "0":
                if x.price < bid:
                    below += x.size
                elif x.price == bid:
                    equal += x.size
        values = np.asarray(
            [first.price, high, low, trades[-1].price, volume, turnover], dtype=float
        )
    tolerance = 8 * np.spacing(np.maximum(abs(bar[:6]), abs(values)))
    if not (abs(values - bar[:6]) <= tolerance).all():
        return Fact("mismatch", bid)
    if any(not x.source for x in trades):
        return Fact("source_unknown", bid)
    return Fact("ok", bid, first.price, below, equal)


def lines(path: Path):
    read = 0
    with gzip.open(_file(path), "rb") as handle:
        while True:
            data = handle.readline(513)
            if not data:
                break
            read += len(data)
            if len(data) > 512 or read > 400_000_000:
                raise ValueError("oversized tape")
            yield data.decode("ascii")


def header(rows, name):
    if next(rows, None) != name.split(","):
        raise ValueError("unrecognized columns")


def windows(
    folder: Path,
    pin: str,
    series: str,
    previous: str,
    z: dict,
    names: tuple[str, ...],
    stop: int,
):
    raw = _read(_file(_root(folder, "manifest.json")), 3_000_000)
    require(sha(raw) == pin and series in SERIES, "different tape")
    info = json.loads(raw, object_pairs_hook=_object)
    require(
        info["series"] == series and info["summary_sha256"] == previous,
        "different decisions",
    )
    for k in ("windows.csv", "trades.csv.gz"):
        p = _file(_root(folder, k))
        require(
            p.stat().st_size < 150_000_000 and file_hash(p) == info["sha256"][k],
            "changed tape file",
        )
    rows = csv.reader(
        io.StringIO(_read(folder / "windows.csv", 3_000_000).decode("utf-8-sig"))
    )
    header(rows, WINDOWS)
    plan = targets(z, stop)
    parsed = {}
    for row in rows:
        tick, asset, symbol, rank, lo, hi, _, status, count, first, last, _ = row
        key = (int(tick), int(asset))
        a, b = key
        require(
            0 <= b < len(names)
            and symbol == names[b] + "-USDT"
            and int(lo) == (a + 1) * TICK_MS
            and int(hi) == (a + 2) * TICK_MS
            and int(count) >= 0
            and key not in parsed,
            "bad tape key",
        )
        parsed[key] = (int(rank), status, int(count), first, last)
    require(
        [(t, i, parsed[t, i][0]) for t, i in sorted(parsed)] == plan,
        "mismatched candidate population",
    )
    ticks = csv.reader(lines(_root(folder, "trades.csv.gz")))
    header(ticks, PRINTS)
    groups = groupby(ticks, key=lambda v: (int(v[0]), int(v[1])))
    for t, i, r in plan:
        _, status, n, first, last = parsed[t, i]
        trades = []
        if status == "ok":
            q = next(groups, None)
            require(
                q is not None and q[0] == (t, i) and 0 < n <= 1_000_000,
                "misaligned tape",
            )
            if q is None:
                raise ValueError("missing prints")
            for v in q[1]:
                if len(v) != 8 or len(trades) >= n or len(v[5]) > 38 or len(v[6]) > 38:
                    raise ValueError("bad printed record")
                trades.append(
                    Trade(
                        int(v[2]), int(v[3]), v[4], Decimal(v[5]), Decimal(v[6]), v[7]
                    )
                )
            require(
                len(trades) == n
                and (trades[0].uid, trades[-1].uid) == (int(first), int(last)),
                "window count or boundary",
            )
        elif status == "empty":
            require(not n, "volume in empty window")
        elif status not in ("missing", "doubtful"):
            raise ValueError("bad window status")
        yield t, i, r, status, trades
    require(next(groups, None) is None, "unplanned prints")

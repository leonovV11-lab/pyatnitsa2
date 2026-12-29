"""V18 public five-minute panels. No credentials or trading API.

Only a non-None Network instance permits HTTPS. Index and SHA pins are
independent of the outcome. Decode ZIPs in memory, never extract them.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from urllib.parse import quote

import numpy as np

import research_crossspot_data as spot
import research_launch_data as raw
from research_launch_holdout_data import _check_march, _complete, _file
from research_launch_prior import Job

DAY, STEP, WARM = 288, 36, 72
INDEX_SHA = "e83bf59455222a1649c8623734ee992f1b655c034dbdaabf3aeabcca78abef07"


# Hours are local calendar hours in Moscow. A slot denotes bar OPEN.
def origin(day: str) -> int:
    return int(datetime.fromisoformat(day + "T00:00:00+03:00").timestamp()) // 300


@dataclass(frozen=True)
class Series:
    quote: str
    start: str
    stop: str
    first_month: str
    archives: int
    total: int

    @property
    def days(self):
        return (date.fromisoformat(self.stop) - date.fromisoformat(self.start)).days

    @property
    def months(self):
        return tuple(
            f"{self.first_month[:4]}-{m:02d}"
            for m in range(int(self.first_month[-2:]), int(self.first_month[-2:]) + 9)
        )


SERIES = {
    "I": Series("USDT", "2023-05-01", "2023-11-01", "2023-02", 3209, 921733915),
    "Q": Series("USDC", "2026-06-01", "2026-12-01", "2026-03", 2515, 495335763),
    "T": Series("USDT", "2026-06-01", "2026-12-01", "2026-03", 4316, 1188933646),
}


@dataclass(frozen=True)
class Item:
    symbol: str
    month: str
    packed: int
    checksum: int

    def __post_init__(self):
        if not (
            4 < len(self.symbol) < 56
            and self.symbol.isalnum()
            and self.symbol.endswith(("USDC", "USDT"))
            and re.fullmatch(r"20[0-9]{2}-(?:0[1-9]|1[0-2])", self.month)
            and type(self.packed) is int
            and type(self.checksum) is int
            and 0 < self.packed <= spot.MAX_ZIP
            and 64 < self.checksum <= 512
        ):
            raise ValueError("unsafe archive metadata")

    @property
    def name(self):
        return self.symbol + "-5m-" + self.month + ".zip"

    @property
    def url(self):
        return raw.BUCKET + "/" + quote(spot.PREFIX + self.symbol + "/5m/" + self.name)


def metadata(b: bytes):
    b = b.replace(b"\r\n", b"\n")
    if hashlib.sha256(b).hexdigest() != INDEX_SHA:
        raise ValueError("changed daily market index")
    return json.loads(b, object_pairs_hook=spot._object)


def index(key: str) -> dict[str, list[Item]]:
    if key not in SERIES:
        raise ValueError("unregistered study period")
    spec = SERIES[key]
    path = Path(__file__).with_name("launch_day_index.json")
    doc = metadata(spot._read(path, 150_000))[key]
    months: dict[str, list[Item]] = {m: [] for m in spec.months}
    total = 0
    for s, fields in sorted(doc.items()):
        if not s.endswith(spec.quote) or len(fields) != 9:
            raise ValueError("inconsistent quote or coverage")
        for m, coded in zip(months, fields, strict=True):
            if coded:
                size, check = divmod(coded, 1000)
                months[m].append(Item(s, m, size, check))
                total += size + check
    if sum(map(len, months.values())) != spec.archives or total != spec.total:
        raise ValueError("unexpected market coverage")
    return months


class Network(Job):
    """One HTTPS client per thread with shared throttle, abort and byte cap."""

    def __init__(self, key):
        super().__init__(Path.cwd())
        self.maxbytes = SERIES[key].total * 115 // 100 + 32_000_000

    def permit(self, maximum):
        with self.pace:
            charge = max(4096, maximum + 1)
            if self.client.stop.is_set() or self.charged + charge > self.maxbytes:
                self.client.stop.set()
                raise raw.AccessStopped("stopped or response budget reached")
            time.sleep(max(0.0, self.last + 0.10 - time.monotonic()))
            if self.client.stop.is_set():
                raise raw.AccessStopped("aborted")
            self.last = time.monotonic()
            self.attempts += 1
            self.charged += charge


def load_file(item: Item, folder: Path | None, network: Network | None):
    def get(suffix, length):
        if folder is not None:
            raw._safe(folder)
            path = _file(folder / (item.name + suffix))
            if path.exists():
                data = spot._read(path, length)
                if len(data) != length:
                    raise ValueError("short cached file " + path.name)
                return data
        if network is None:
            raise FileNotFoundError(item.name + suffix)
        return network.request(item.url + suffix, length)

    return get(".CHECKSUM", item.checksum), get("", item.packed)


def calendar(month: str):
    if not any(month in item.months for item in SERIES.values()):
        raise ValueError("outside the daily study calendar")
    return raw._utc_grid(month)


def decode(item: Item, c: bytes, b: bytes):
    if (len(c), len(b)) != (item.checksum, item.packed):
        raise ValueError("unexpected archive sizes")
    data = spot.checked_csv(item.name, b, c)
    digest = raw._digest(data)
    complete, skipped = _complete(item.symbol, item.month, data)
    repeated: list[int] = []
    terminal: list[int] = []
    partial: list[int] = []
    slots, values = raw._parse_grid(
        complete,
        item.month,
        calendar(item.month),
        duplicates=repeated,
        terminal=terminal,
        partial=partial,
    )
    if partial and item.symbol != "VELODROMEUSDT":
        raise ValueError("unexpected shortened November bar")
    info = {
        "sha256": spot._digest(item.name, c),
        "csv_sha256": digest,
        "rows": len(slots),
        "excluded_partial": skipped,
        "terminal": terminal,
        "partial": partial,
        "duplicates": repeated,
    }
    return slots, values, info


def month(
    items: list[Item],
    folder: Path | None,
    network: Network | None,
    workers: int,
    record: dict,
):
    m = items[0].month
    names = tuple(t.symbol for t in items)
    if (
        not 1 <= workers <= 6
        or names != tuple(sorted(set(names)))
        or any(t.month != m for t in items)
    ):
        raise ValueError("invalid universe, month or concurrency")
    first, n = calendar(m)
    grid = np.full((n, len(items), 9), np.nan, dtype=np.float64)

    def one(pair):
        col, item = pair
        try:
            slots, values, info = decode(item, *load_file(item, folder, network))
            grid[slots, col, :] = values
            return item.symbol, info
        except Exception as err:
            if network is not None:
                network.client.stop.set()
            raise ValueError(f"invalid {item.name}: {err}") from err

    with ThreadPoolExecutor(max_workers=workers) as pool:
        files = dict(pool.map(one, enumerate(items)))
    _check_march(m, files)
    if folder is not None and (folder / "download.json").exists():
        pins = raw._read_json(_file(folder / "download.json"))
        if pins.get("month") != m or pins.get("files") != {
            s: f["sha256"] for s, f in files.items()
        }:
            raise ValueError("unexpected archive pins")
    record[m] = files
    return first // 300, names, grid


def blocks(chunks, first: int, stop: int):
    """Past/future boundary is exact. Missing assets never disappear from the past."""
    if first >= stop or first % STEP or stop % STEP:
        raise ValueError("block calendar")
    wanted = first
    tail = None
    prior_end = None
    previous = ()
    for t0, names, g in chunks:
        n = len(g)
        if (
            n < DAY
            or n % STEP
            or t0 % STEP
            or g.shape != (n, len(names), 9)
            or tuple(sorted(set(names))) != names
            or (prior_end is not None and prior_end != t0)
        ):
            raise ValueError("broken continuity or column order")
        prior_end = t0 + n
        merged = tuple(sorted(set(previous) | set(names)))
        coordinates = {key: i for i, key in enumerate(merged)}
        old = [coordinates[s] for s in previous]
        new = [coordinates[s] for s in names]
        for t in range(max(first, t0), min(stop, prior_end), STEP):
            if t != wanted:
                raise ValueError("missing intervals")
            offset = t - t0
            if offset >= DAY:
                yield t, names, g[offset - DAY : offset], g[offset : offset + STEP]
            else:
                if tail is None:
                    raise ValueError("insufficient warmup for first block")
                prev = np.full((DAY, len(merged), 9), np.nan)
                future = np.full((STEP, len(merged), 9), np.nan)
                prev[: DAY - offset, old] = tail[offset:]
                prev[DAY - offset :, new] = g[:offset]
                future[:, new] = g[offset : offset + STEP]
                yield t, merged, prev, future
            wanted += STEP
        tail = g[-DAY:].copy()
        previous = names
        del g
    if wanted != stop:
        raise ValueError("missing end of replay")

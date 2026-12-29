"""Pinned public 5m archive inventory for V19. Offline unless --fetch is given.

Each local packet is the unmodified concatenation of the listed checksums and
ZIPs, in symbol order. Prefixes and byte lengths come only from the pinned
manifest. The SHA-256 and member name of every single archive are verified.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from urllib.parse import quote

import research_crossspot_data as spot
import research_launch_data as raw
from research_launch_day_input import _root
from research_launch_holdout_data import _file
from research_launch_prior import Job

MONTHS = tuple(
    f"{y}-{m:02}"
    for y in (2017, 2018, 2019)
    for m in range(1, 13)
    if y > 2017 or m >= 11
)
DAYS = tuple(f"2026-12-{d:02}" for d in range(1, 29))
PERIODS = {"old": MONTHS, "dec": DAYS}
DIGEST = {
    "old": "347fe818c583f79e5e27990a620b7efaf7f123c6229db8020c450284d3bcf4eb",
    "dec": "07499011f3aa1b9c8e3748a3e98f25f02bd26a6cd50dc7df6fb35580dd325722",
}
SIZE = {"old": (870, 256815017), "dec": (15106, 133165049)}


@dataclass(frozen=True)
class Archive:
    symbol: str
    period: str
    packed: int
    checksum: int

    def __post_init__(self):
        if not (
            self.period in MONTHS + DAYS
            and self.symbol.isalnum()
            and self.symbol.endswith("USDT")
            and 4 < len(self.symbol) < 56
            and type(self.packed) is int
            and 0 < self.packed <= (200_000 if self.period in DAYS else spot.MAX_ZIP)
            and type(self.checksum) is int
            and 64 < self.checksum <= 512
        ):
            raise ValueError("unsafe inventory record")

    @property
    def name(self):
        return f"{self.symbol}-5m-{self.period}.zip"

    @property
    def size(self):
        return self.packed + self.checksum

    @property
    def url(self):
        kind = "daily" if self.period in DAYS else "monthly"
        return (
            raw.BUCKET
            + "/"
            + quote(f"data/spot/{kind}/klines/{self.symbol}/5m/{self.name}")
        )


def read_index(tag: str, body: bytes):
    normalized = body.replace(b"\r\n", b"\n")
    if tag not in PERIODS or raw._digest(normalized) != DIGEST[tag]:
        raise ValueError("unregistered archive inventory")
    return json.loads(normalized, object_pairs_hook=spot._object)


def catalog(tag: str) -> dict[str, list[Archive]]:
    if tag not in PERIODS:
        raise ValueError("unregistered study")
    f = Path(__file__).with_name(f"launch_carry_{tag}.json")
    data = read_index(tag, spot._read(_file(f), 160000))
    out: dict[str, list[Archive]] = {p: [] for p in PERIODS[tag]}
    for s, row in sorted(data.items()):
        for p, val in zip(out, row, strict=True):
            if val:
                out[p].append(Archive(s, p, *divmod(val, 1000)))
    if (
        any(not lst for lst in out.values())
        or (
            sum(map(len, out.values())),
            sum(i.size for lst in out.values() for i in lst),
        )
        != SIZE[tag]
    ):
        raise ValueError("unexpected market coverage")
    return out


def grid(period):
    if period in MONTHS:
        return raw._utc_grid(period)
    if period in DAYS:
        return int(datetime.fromisoformat(period).replace(tzinfo=UTC).timestamp()), 288
    raise ValueError("foreign period")


def unpack(items, packet):
    if len(packet) != sum(x.size for x in items):
        raise ValueError("wrong packet size")
    cursor = 0
    for item in items:
        c = packet[cursor : cursor + item.checksum]
        b = packet[cursor + item.checksum : cursor + item.size]
        cursor += item.size
        spot.checked_csv(item.name, b, c)
        yield c, b


HALT_SHA = "7a7a4c0ef2e107842a9c7af140447214556fb6990a69b9c0026c995b553aafb4"


@cache
def halts():
    path = Path(__file__).with_name("launch_carry_halts.json")
    b = spot._read(_file(path), 200000).replace(b"\r\n", b"\n")
    if raw._digest(b) != HALT_SHA:
        raise ValueError("changed halt inventory")
    return json.loads(b, object_pairs_hook=spot._object)


def complete(data: bytes, period: str, pin):
    """Keep only whole, aligned rows from an explicitly reviewed archive.

    Never assume a shifted observation was available on a grid boundary.
    Neither early nor late reassignment of a shifted row is permitted.
    """
    if period not in MONTHS or raw._digest(data) != pin[0]:
        raise ValueError("changed historical interval")
    base, n = grid(period)
    extra, seen = raw.RECORDS[13].subn(b"", data)
    if extra or not 0 < seen <= n:
        raise ValueError("unexpected legacy record format")
    kept = []
    omitted = []
    last = base * 1000 - 1
    for row in data.splitlines(keepends=True):
        fields = row.split(b",", 7)
        begin = int(fields[0])
        end = int(fields[6])
        if not last < begin <= end < (base + n * 300) * 1000:
            raise ValueError("unordered, overlapping or foreign interval")
        if begin % 300000 or end - begin != 299999:
            omitted.append([begin, end])
        else:
            kept.append(row)
        last = end
    if not kept or len(omitted) != pin[1] or seen != len(kept) + len(omitted):
        raise ValueError("legacy gap count mismatch")
    return b"".join(kept), omitted


# UTC end-of-day precision .999000 before a halt, also confirmed by
# 1,440 minute candles. The next day's first observed bar starts at
# 14:30 UTC. No OHLCV value or source timestamp is rewritten.
GAPS = {
    (
        "CYPHBUSDT",
        "2026-12-10",
    ): "a9eb956599f64b814c05a7ebfa84171c0123efac1c06a0263872ee018b35ad4b",
    (
        "SNXXBUSDT",
        "2026-12-07",
    ): "2e0ca9d33561eae0a04629ae3ed810a300ae970ed6d047cf3a0073b23d7e220b",
}


def extract(item: Archive, check: bytes, body: bytes):
    if (len(check), len(body)) != (item.checksum, item.packed):
        raise ValueError("size differs from inventory")
    data = spot.checked_csv(item.name, body, check)
    dup: list[int] = []
    trimmed: list[int] = []
    omitted = []
    if item.period in MONTHS:
        irregular = halts().get(item.name)
        if irregular:
            data, omitted = complete(data, item.period, irregular)
    pin = GAPS.get((item.symbol, item.period))
    if pin and raw._digest(data) != pin:
        raise ValueError("changed terminal-day data")
    slots, values = raw._parse_grid(
        data,
        item.period[:7],
        grid(item.period),
        duplicates=dup,
        terminal=trimmed,
        gap_after_end=bool(pin),
    )
    if pin and trimmed != [287]:
        raise ValueError("unexpected terminal record")
    return (
        slots,
        values,
        {
            "sha256": spot._digest(item.name, check),
            "rows": len(slots),
            "missing": grid(item.period)[1] - len(slots),
            "duplicates": dup,
            "terminal": trimmed,
            "omitted": omitted,
        },
    )


class Gate(Job):
    """Use only the project's HTTPS archive client, including its stop signal."""

    def __init__(self, tag: str, root: Path):
        super().__init__(root)
        files, size = SIZE[tag]
        self.budget = int(1.15 * (size + files * 4096)) + 5_000_000

    def permit(self, maximum):
        with self.pace:
            charge = max(4096, maximum + 1)
            if self.client.stop.is_set() or self.charged + charge > self.budget:
                self.client.stop.set()
                raise raw.AccessStopped("research download stopped")
            time.sleep(max(0.0, self.last + 0.10 - time.monotonic()))
            if self.client.stop.is_set():
                raise raw.AccessStopped("aborted")
            self.last = time.monotonic()
            self.attempts += 1
            self.charged += charge


def capture(path: Path, items: list[Archive], network: Gate | None, workers: int):
    names = [x.symbol for x in items]
    if (
        not 1 <= workers <= 6
        or names != sorted(set(names))
        or len({t.period for t in items}) != 1
    ):
        raise ValueError("invalid packet members")
    size = sum(x.size for x in items)
    if size > 42_000_000:
        raise ValueError("size limit exceeded")
    _root(path.parent, path.name)
    if _file(path).exists():
        packet = spot._read(path, size)
        for _ in unpack(items, packet):
            pass
        return packet
    if network is None:
        raise FileNotFoundError(path.name)
    if shutil.disk_usage(path.parent).free < size + 600_000_000:
        raise raw.AccessStopped("insufficient storage")

    def pair(item: Archive):
        try:
            c = network.request(item.url + ".CHECKSUM", item.checksum)
            b = network.request(item.url, item.packed)
            spot.checked_csv(item.name, b, c)
            return c + b
        except Exception as exc:
            network.client.stop.set()
            raise ValueError(f"{item.name}: {exc}") from exc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        packet = b"".join(pool.map(pair, items))
    if len(packet) != size:
        raise ValueError("incomplete packet")
    with path.open("xb") as f:
        f.write(packet)
    if spot._read(path, size) != packet:
        raise ValueError("packet write incomplete")
    return packet


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", choices=tuple(SIZE))
    p.add_argument("root", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=5)
    args = p.parse_args()
    target = _root(args.root, args.tag)
    index = catalog(args.tag)
    if args.fetch:
        target.mkdir(parents=True, exist_ok=True)
    gate = Gate(args.tag, target) if args.fetch else None
    for period, items in index.items():
        raw_data = capture(target / (period + ".bin"), items, gate, args.workers)
        print(period, len(items), len(raw_data), raw._digest(raw_data), flush=True)


if __name__ == "__main__":
    main()

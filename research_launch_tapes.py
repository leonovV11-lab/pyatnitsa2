"""Read selected outcome windows offline from the frozen spot archives.

Tick zero is 2024-12-30 00:00 MSK. Each returned row is the candle opening
at its tick, in research_launch_data.FIELDS order. Its full contents are
known only at the end of the candle. Do not use them to rank decisions.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import research_crossspot_data as spot
import research_launch_daily as daily
import research_launch_data as raw
from research_launch_panel import START, WEEK

Request = tuple[str, int, int]
_ZERO = int(START.timestamp()) // 300
_STOP = 104 * WEEK
_DECEMBER = tuple(f"2026-12-{i:02}" for i in range(1, 28))

# SHA-256 of each original download.json, including the exact set of ZIPs.
# These pins bind absences as well as individual ZIP hashes. They allow a
# sparse replay without scanning all listings or decoding unrelated symbols.
_PINS = {
    "raw/2024-09": "04af402e99ffd3dd50a9fdc8cf7607150e380d46268cd7120da02cfd8716cccd",
    "raw/2024-10": "5064f4bdd33a5cdcf0bf3bfaea876fb1cf5ce6d7a01f5f86962148da82cab1f8",
    "raw/2024-11": "91bd83cfa730611f15d3621b68217bba594b681bdf0dd430feb3d3fc33e72fac",
    "raw/2024-12": "fc07e6ff8e318a1696f126cf7d1649db6da34cce8108cd51979dc0c1f0479087",
    "raw/2025-01": "fd88e5098046e004f0a0a678f0a0546488cf1f7dce1469c3032b2d618943109b",
    "raw/2025-02": "87b117640afd9c826a40bbc738f55d1ee9afa978aec2a39b27c2b1592d0b7f23",
    "raw/2025-03": "010dc9bc9bc741461ee5ec4df71824ac625311e08494f00dad6f46bef28f4453",
    "raw/2025-04": "0ec14de7dc04e3a02f0149f5b06f8b58153f20180cdef21914a1dd3848c8ee44",
    "raw/2025-05": "a1d71ac6c5c38f842a047d058d1f513b091d0da4d29bfe0a96b0098b2bd9c7c5",
    "raw/2025-06": "f1924ce0618e134a1514a3c36d788f7f8e3748659b8d72d8766ca43d30018320",
    "raw/2025-07": "d175d4889feab22a878827518d4d7113fb50824470b74373d644f5e08d6e0353",
    "raw/2025-08": "145ca34e1ed67fa7e1cdc57377715feab0f9cba055d1dc59d9185e12841bc221",
    "raw/2025-09": "985f0d062c82a9aa1dcf7d139a73f1942dc892f6d1e7b5c5c9ca76e6ec102113",
    "raw/2025-10": "cdc8cde8166f14f27f9ee8c93a61c9e07c11b820ed428f12b99e7f2e44657afd",
    "raw/2025-11": "5668fcf1c52db6eb3572bf4c32199725f27b7d7be3f8faaccf90ecf4d8423ad8",
    "raw/2025-12": "67bd8f8f7a50aee1158ae02e2e0225492c0c8e95e647a531a2dee1b126447ec4",
    "raw/2026-01": "c044d877e1bda8b71c3405925460fcad0e2aabc12eeae109c934f27f20c94f81",
    "raw/2026-02": "0f8e811127e07499053b1ca9d3fcf28896273b3707aa5b6afa6d36eac28368a9",
    "raw/2026-03": "a5b61ea3160f6fa8a2e7452af063e0fb13817753ceb1276a9712143993beb6f7",
    "raw/2026-04": "0550bbc0897f964b838ad435266ac776ba1d6e2f4660060916e5c776949523e0",
    "raw/2026-05": "c75ef5fa195678d52dd8bf688a25f94aab12e66101c111d15402d72044e688c0",
    "raw/2026-06": "663e077e9e4d66b14d83488db8c9f39de89298f296c078c9df81b6e4b2478ece",
    "raw/2026-07": "d4cd358236a682806c8613fc23c467ce2347343995ded6428b671d08378229ab",
    "raw/2026-08": "a9c38465a9ac49ffd5052061cb0c11651a81d5007d758aeca2889a53cda9d02c",
    "raw/2026-09": "2b6ff2e59c5ddc6843040326389c726046f88b99e93f1f5320005b63eaf7ee08",
    "raw/2026-10": "afc0ab34b24668fbf17d69320781ddaba37dc05b673d22fd2e6c08df858f4c19",
    "raw/2026-11": "41e3bc06b49d77967de884e98c139f7f2ada9d3a1cff070f4484e28de20addea",
    "extra/daily": "17ba1aebebc30b6e9e9bf152262d50b5b02680f959fe931540839d25d5eb19f1",
    "stub10/daily": "f9536164d75c8c1e645683247c5ec002514df644ba80b9ad1d5541f972c855db",
    "finish12/daily": "0ae0471b8a6a21a90b59219873a2743f675293bba86bdddef700f2b296ffdecd",
}


def _pins(folder: Path, expected: str) -> dict[str, str]:
    data = spot._read(folder / "download.json", 4_000_000)
    if raw._digest(data) != expected:
        raise ValueError(f"changed archive manifest: {folder.name}")
    return json.loads(data, object_pairs_hook=spot._object)["files"]


def _source(period: str) -> str:
    if len(period) == 7:
        return "raw/" + period
    if period <= daily.DAYS[-1]:
        return "extra/daily"
    if period < _DECEMBER[-1]:
        return "stub10/daily"
    return "finish12/daily"


def _read(folder: Path, pins: dict[str, str], symbol: str, period: str):
    """Return sparse indices relative to the beginning of the UTC month."""
    if len(period) == 7:
        if symbol not in pins:
            return None
        return raw._decode(folder.parent, symbol, period, pins[symbol])

    name = daily._filename(symbol, period)
    if name not in pins:
        return None
    day = raw._safe(folder / period)
    # The original reader checks exact lengths, digest, member, CRC, clock
    # and UTC date. Bound the local sizes before passing them as read limits.
    zsize = raw._safe(day / name).stat().st_size
    csize = raw._safe(day / (name + ".CHECKSUM")).stat().st_size
    if not (0 < zsize <= daily.MAX_ZIP and 0 < csize <= 512):
        raise ValueError(f"invalid daily ZIP or checksum size: {name}")
    target = (symbol, period, zsize, csize)
    idx, values, _ = daily._decode(folder, [target], pins, calendar=_DECEMBER)
    return idx, values


def _key(request: Request, names: set[str], training=False) -> Request:
    symbol, tick, size = request
    if not isinstance(symbol, str) or symbol not in names:
        raise ValueError("symbol outside the frozen spot dictionary")
    if any(
        not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
        for i in (tick, size)
    ):
        raise ValueError("expected integer tick and bar count")
    tick, size = int(tick), int(size)
    if (
        tick < (-16 * WEEK - 12 if training else 0)
        or not 1 <= size <= WEEK
        or tick + size > _STOP
    ):
        raise ValueError("expected 1..2016 archived bars inside study boundaries")
    return symbol, tick, size


def _periods(tick: int, size: int):
    cursor = _ZERO + tick
    stop = cursor + size
    while cursor < stop:
        date = datetime.fromtimestamp(cursor * 300, UTC).date().isoformat()
        if date >= _DECEMBER[0]:
            yield date
            cursor += 288 - cursor % 288
        else:
            month = date[:7]
            yield month
            first, bars = raw._calendar(month)
            cursor = first // 300 + bars


def windows(
    root: Path, requests: list[Request], *, training=False
) -> dict[Request, np.ndarray]:
    """Read [tick, tick + count) for each unique (symbol, tick, count).

    Use absolute five-minute ticks in weeks 0..103. Training also permits
    the 16 warm-up weeks and their initial closed hour. A window may cross
    a week, month, or snapshot boundary. Only a genuine gap or a verified
    absence gives NaNs. Missing or changed pinned files raise an error.
    """
    if not requests:
        return {}
    root = daily._base(root)
    names = set(daily._fixed(root / "raw"))
    keys = dict.fromkeys(_key(r, names, training) for r in requests)
    groups: dict[tuple[str, str], list[Request]] = defaultdict(list)
    for key in keys:
        symbol, tick, count = key
        for period in _periods(tick, count):
            groups[period, symbol].append(key)

    result = {k: np.full((k[2], len(raw.FIELDS)), np.nan) for k in keys}
    manifests = {}
    for (period, symbol), members in groups.items():
        source = _source(period)
        if source not in manifests:
            folder = daily._base(root / source)
            manifests[source] = folder, _pins(folder, _PINS[source])
        folder, pins = manifests[source]
        block = _read(folder, pins, symbol, period)
        if block is None:
            continue
        slots, values = block
        absolute = slots + (raw._calendar(period[:7])[0] // 300 - _ZERO)
        for key in members:
            _, tick, count = key
            lo, hi = np.searchsorted(absolute, [tick, tick + count])
            result[key][absolute[lo:hi] - tick] = values[lo:hi]
    return result

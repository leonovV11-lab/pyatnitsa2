"""Pinned pre-test OKX SPOT universe, strict public 5m historical packets.

No instruments are inferred from today's survivors. Metadata in the manifest
is a deterministic projection of the 12 December public instrument response.
The packet is length-prefixed JSON responses under bounded gzip. No pickle.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_day_source import DAY, origin
from research_launch_holdout_data import _file

START = origin("2026-12-15")
STOP = origin("2026-12-29")
WARM = START - 697 * 12
TICK_MS = 300_000
RANGES = {
    "O": (WARM, STOP),
    # V24 pre-registered, market-wide retrospective summer packets.
    **{
        f"S{year % 100}{tag}": (a, b)
        for year in (2022, 2023, 2024)
        for t in (origin(f"{year}-07-21"),)
        for tag, a, b in (
            ("W", t - 697 * 12, t),
            ("A", t, t + 31 * DAY),
            ("B", t + 31 * DAY, t + 50 * DAY),
        )
    },
    # Additional, predeclared V21 packets. No extensions of V20's clock.
    # Earlier V22 development-independent calendar, through 19 September.
    "T7": (origin("2026-08-01") - 697 * 12, origin("2026-08-01")),
    "T8": (origin("2026-08-01"), origin("2026-09-01")),
    "T9": (origin("2026-09-01"), origin("2026-09-20")),
    "Q9": (origin("2021-09-01"), origin("2021-10-01")),
    "Q10": (origin("2021-10-01"), origin("2021-11-01")),
    "Q11": (origin("2021-11-01"), origin("2021-12-01")),
    "Q12": (origin("2021-12-01"), origin("2022-01-01")),
    "U": (STOP, STOP + DAY),
    "A": (WARM - 56 * DAY, WARM - 28 * DAY),
    "B": (WARM - 28 * DAY, WARM),
}
# Quotes, cash substitutes and the BRL instrument are excluded by name.
FIAT = frozenset(
    ["BRL1", "AUDM", "PYUSD", "RLUSD", "USAT", "USDC", "USD1", "USDS", "USDG"]
)
PIN = "8d5a11493d4377d4a814839edde8ea61476fd214e18a0d0b63120ddcd1206836"
RAW_PIN = "31374c9c3cc262df28d935d27efd2a72d5482b15396258ef21cb47e5f843c65c"
MAX_PAGES = 52
MAX_BODY = 125_000
MAX_PACKED = 1_100_000


@dataclass(frozen=True)
class Instrument:
    coin: str
    listed: int
    expiration: int
    lot: str
    minimum: str
    tick: str
    category: str

    @property
    def symbol(self):
        return self.coin + "-USDT"

    @property
    def first(self):
        return first_tick(self, "O")


# SPOT snapshot contTdSwTime for all instruments first listed in the
# observation clock. listTime includes the pre-quote or auction hour.
CONTINUOUS = {
    "ARKM": (1723698000000, 1723701600000),
    "BOME": (1723712400000, 1723716000000),
    "DOGS": (1724670000000, 1724673600000),
    "PIXEL": (1723705200000, 1723708800000),
    "POL": (1725451200000, 1725454800000),
    "AEON": (1785146400000, 1785150000000),
    "CP": (1788355800000, 1788359400000),
    "DOS": (1786611600000, 1786615200000),
    "GRVT": (1785416400000, 1785420000000),
    "PONS": (1789479000000, 1789482600000),
    "SLX": (1783681200000, 1783684800000),
    "VVV": (1789477200000, 1789480800000),
    "AERO": (1794402000000, 1794405600000),
    "CT": (1790758800000, 1790762400000),
    "STRN": (1796814000000, 1796817600000),
    "XDP": (1790596800000, 1790600400000),
}


def first_tick(i: Instrument, section: str):
    if section not in RANGES:
        raise ValueError("unregistered OKX packet period")
    listed, open_ms = CONTINUOUS.get(i.coin, (i.listed, i.listed))
    if listed != i.listed or open_ms < listed:
        raise ValueError("listing metadata mismatch")
    return max(RANGES[section][0], (open_ms + TICK_MS - 1) // TICK_MS)


def sha(b: bytes):
    return hashlib.sha256(b).hexdigest()


def instruments():
    path = Path(__file__).with_name("launch_okx_instruments.json")
    data = _read(_file(path), 60_000).replace(b"\r\n", b"\n")
    if sha(data) != PIN:
        raise ValueError("unexpected OKX instruments")
    out = {}
    for coin, (listed, exp, lot, minimum, tick, category) in json.loads(
        data, object_pairs_hook=_object
    ).items():
        if (
            not re.fullmatch(r"[A-Z0-9]{1,20}", coin)
            or category not in ("1", "3", "4")
            or not (0 < int(listed) < START * TICK_MS)
            or not all(
                math.isfinite(float(s)) and float(s) > 0 for s in (lot, minimum, tick)
            )
        ):
            raise ValueError("unexpected OKX symbol")
        out[coin] = Instrument(
            coin, int(listed), int(exp or 0), lot, minimum, tick, category
        )
    if len(out) != 497:
        raise ValueError("incomplete snapshot")
    return out


def active():
    return {
        k: i
        for k, i in instruments().items()
        if i.category == "1"
        and k not in FIAT
        and (not i.expiration or i.expiration > START * TICK_MS)
    }


def parse(body: bytes, before: int):
    return parse_candles(body, before, TICK_MS)


def parse_candles(body: bytes, before: int, unit: int):
    """Newest first. Both volume fields quote USDT. Times in units of a bar."""
    if unit not in (60_000, TICK_MS):
        raise ValueError("unsupported candle length")
    if not 0 < len(body) <= MAX_BODY:
        raise ValueError("oversized or empty exchange response")
    doc = json.loads(body, object_pairs_hook=_object)
    if (
        not isinstance(doc, dict)
        or doc.get("code") != "0"
        or not isinstance(doc.get("data"), list)
    ):
        raise ValueError("unsuccessful public response")
    data = doc["data"]
    if not 0 < len(data) <= 300 or any(
        not isinstance(r, list)
        or len(r) != 9
        or r[-1] != "1"
        or not all(type(v) is str and 0 < len(v) <= 48 for v in r)
        or not r[0].isdigit()
        or len(r[0]) != 13
        for r in data
    ):
        raise ValueError(f"malformed or unfinished {unit // 60000}m candles")
    ts = np.array([int(r[0]) for r in data], dtype=np.int64)
    ids = ts // unit
    if np.any(ts % unit) or ids[0] >= before or np.any(np.diff(ids) >= 0):
        raise ValueError("misaligned, unordered or out-of-bounds candles")
    x = np.array([r[1:8] for r in data], dtype=float)
    o, h, l, c, v, q, q2 = x.T
    if (
        not np.isfinite(x).all()
        or np.any(l <= 0)
        or np.any(l > np.minimum(o, c))
        or np.any(h < np.maximum(o, c))
        or np.any(v < 0)
        or np.any(q < 0)
        or not np.array_equal(q, q2)
        or np.any((v == 0) != (q == 0))
    ):
        raise ValueError("invalid price or spot volume")
    # Allow one 1e-8 USDT reporting unit plus floating-point conversion.
    eps = 1e-8 + np.spacing(q) * 8
    if np.any(q < l * v - eps) or np.any(q > h * v + eps):
        raise ValueError("quote turnover incompatible with OHLC and volume")
    # Only quote value and base amount are supplied. Never infer buy flow
    # or a transaction count from aggregate candles.
    bars = np.full((len(x), 9), np.nan)
    bars[:, :6] = x[:, :6]
    bars[:, 6] = v > 0
    return ids, bars


# Two incomplete warm-up bars on 2026-11-19. Keep the responses verbatim.
# All other non-final bars remain a hard error. No substitute quote is used.
QUARANTINE = {
    ("SUI-USDT", 5983872): (
        "55686799c795ff5f4908b919e40842737a848d11e3f8acae499fe3747566514b",
        1795102500000,
    ),
    ("FLOW-USDT", 5983872): (
        "1709bbbd3a777c50cca04159358a576bdbe4f7405c2a90bf6a8d96f09b646f71",
        1795102500000,
    ),
}


def page(i: Instrument, body: bytes, before: int):
    pin = QUARANTINE.get((i.symbol, before))
    omitted = []
    if pin is not None:
        if len(body) > MAX_BODY or sha(body) != pin[0]:
            raise ValueError("re-review changed historical exception")
        doc = json.loads(body, object_pairs_hook=_object)
        rows = doc["data"]
        invalid = [j for j, r in enumerate(rows) if r[8] != "1"]
        if len(invalid) != 1 or invalid[0] in (0, len(rows) - 1):
            raise ValueError("wrong number or location of unfinished candles")
        j = invalid[0]
        if (
            int(rows[j][0]) != pin[1]
            or rows[j][8] != "0"
            or int(rows[j - 1][0]) != pin[1] + TICK_MS
            or int(rows[j + 1][0]) != pin[1] - TICK_MS
        ):
            raise ValueError("unexpected timestamp of unfinished bar")
        del rows[j]
        omitted.append(pin[1])
        body = json.dumps(doc, separators=(",", ":")).encode()
    ids, prices = parse(body, before)
    return ids, prices, omitted


def prepare(i: Instrument, pages: list[bytes]):
    if not 0 < len(pages) <= MAX_PAGES or any(
        not 0 < len(p) <= MAX_BODY for p in pages
    ):
        raise ValueError("invalid page size or count")
    raw = (i.symbol + "\n").encode() + b"".join(
        len(p).to_bytes(4, "big") + p for p in pages
    )
    return gzip.compress(raw, compresslevel=5, mtime=0)


# For these historical listings OKX ends the backwards scan with a final empty
# response. These are the first *returned* ticks, not revised listing times.
# Retain the empty frame and count the earlier gap as missing. An empty
# response anywhere else, or without a previous valid page, remains fatal.
ARCHIVE_START = {
    ("S22W", "GALFT"): 5519892,
    ("S22B", "LDO"): 5540376,
    ("Q9", "AGLD"): 5435532,
    ("Q9", "DYDX"): 5437049,
    ("Q9", "GALA"): 5441016,
    ("Q9", "ILV"): 5436696,
    ("Q11", "CVX"): 5459724,
    ("Q11", "ENS"): 5454732,
    ("Q11", "IMX"): 5453724,
    ("Q11", "NFT"): 5455416,
    ("Q11", "PEOPLE"): 5459736,
    ("Q12", "AR"): 5467824,
    ("Q12", "BICO"): 5461212,
    ("Q12", "RAY"): 5465784,
    ("Q12", "WIN"): 5461450,
    ("Q12", "WOO"): 5465208,
}


def known_end(i: Instrument, section: str, before: int, raw: bytes):
    return (
        ARCHIVE_START.get((section, i.coin)) == before
        and raw == b'{"code":"0","data":[],"msg":""}'
    )


def decode(i: Instrument, packet: bytes, section: str = "O"):
    first = first_tick(i, section)
    begin, stop = RANGES[section]
    if first >= stop:
        raise ValueError("symbol not listed in this part")
    if not 0 < len(packet) <= MAX_PACKED:
        raise ValueError("invalid packet length")
    obj = zlib.decompressobj(31)
    raw = obj.decompress(packet, MAX_PAGES * (MAX_BODY + 4) + 64)
    header = (i.symbol + "\n").encode()
    if (
        not obj.eof
        or obj.unused_data
        or obj.unconsumed_tail
        or not raw.startswith(header)
    ):
        raise ValueError("unexpected or truncated packet")
    p = len(header)
    pages = []
    before = stop
    series = []
    excluded = []
    final_frame = {}
    while p < len(raw):
        if before <= first or len(pages) >= MAX_PAGES:
            raise ValueError("excess packet history")
        n = int.from_bytes(raw[p : p + 4], "big")
        p += 4
        if n > MAX_BODY or p + n > len(raw):
            raise ValueError("invalid frame")
        body = raw[p : p + n]
        if series and known_end(i, section, before, body):
            if p + n != len(raw):
                raise ValueError("data after end of history")
            pages.append([before, sha(body), 0])
            final_frame["no_earlier_data"] = before
            break
        ids, bars, omitted = page(i, body, before)
        excluded.extend(omitted)
        pages.append([before, sha(body), len(ids) + len(omitted)])
        before = int(ids[-1])
        mask = ids >= first
        series.append((ids[mask], bars[mask]))
        p += n
    if (before > first and not final_frame) or not series:
        raise ValueError("insufficient history")
    slots = np.concatenate([r[0] for r in series])[::-1] - begin
    quotes = np.concatenate([r[1] for r in series])[::-1]
    if not len(slots) or np.any(np.diff(slots) <= 0) or slots[-1] >= stop - begin:
        raise ValueError("invalid clock")
    return (
        slots,
        quotes,
        {
            "symbol": i.symbol,
            "first": first,
            "stop": stop,
            "rows": len(slots),
            "missing": stop - first - len(slots),
            "inactive": int((quotes[:, 6] == 0).sum()),
            "sha256": sha(packet),
            "body": sha(raw),
            "pages": pages,
            "excluded_ms": excluded,
            **final_frame,
        },
    )

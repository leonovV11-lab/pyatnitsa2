"""Reconcile a 24h overlap and append settled rates through 2026-12-21 00:00 UTC.

python research_launch_funding_tail.py fetch ORIGINAL TAIL
python research_launch_funding_tail.py verify ORIGINAL TAIL

Only fetch permits HTTPS. Both commands use the original verified symbol list.
An empty history contributes no payments. The original snapshot stays read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

import research_crossspot_data as spot
import research_launch_funding as funding

PIN = "98185004aa478ef30940c8e7e421b86bf7f6085a5e3053b6b5eab8ebe19fba6b"
DAY = 24 * funding.HOUR_MS
START = funding.END - DAY
STOP = funding.END + 21 * DAY
LIMIT = 200
HOST = "fapi.binance.com"
PATH = "/fapi/v1/fundingRate"
QUERY = [f"https://{HOST}{PATH}", START, STOP - 1, LIMIT]
MAX_BYTES = 20_000_000
MAX_CALLS = 900
MAX_PAGE = 100_000
History = tuple[str, np.ndarray, np.ndarray, np.ndarray]


def _page(data: bytes, symbol: str, cursor: int):
    if not START <= cursor < STOP:
        raise ValueError("Funding cursor outside tail dates")
    rows = json.loads(data, object_pairs_hook=spot._object)
    if (
        isinstance(rows, dict)
        and type(rows.get("code")) is int
        and rows["code"] == -1121
        and cursor == START
    ):
        return [], 0, 0, "unsupported"
    if not isinstance(rows, list) or len(rows) > LIMIT:
        raise ValueError(f"Invalid funding page for {symbol}")
    previous = cursor - 1
    events = []
    for row in rows:
        if not isinstance(row, dict) or row.get("symbol") != symbol:
            raise ValueError(f"Wrong funding symbol for {symbol}")
        stamp = row.get("fundingTime")
        if type(stamp) is not int or not cursor <= stamp < STOP or stamp < previous:
            raise ValueError(f"Invalid funding time for {symbol}")
        previous = stamp
        kind = row.get("rateType", "Regular")
        if kind == "Special":
            continue
        if kind != "Regular" or (events and events[-1][0] >= stamp):
            raise ValueError(f"Invalid or duplicate payment for {symbol}")
        rate, price = row.get("fundingRate"), row.get("markPrice")
        if (
            not isinstance(rate, str)
            or not funding.NUMBER.fullmatch(rate.removeprefix("-"))
            or abs(float(rate)) >= 1
            or (
                price not in (None, "")
                and (not isinstance(price, str) or not funding.NUMBER.fullmatch(price))
            )
        ):
            raise ValueError(f"Invalid rate or mark for {symbol}")
        events.append((stamp, float(rate), float(price or 0) or np.nan))
    # Repeat a trailing Special timestamp in case its Regular is on the next page.
    nxt = 0
    if len(rows) == LIMIT:
        nxt = previous + int(bool(events) and events[-1][0] == previous)
        if nxt <= cursor:
            raise ValueError("Nonadvancing funding cursor")
        if nxt == STOP:
            nxt = 0
    status = "empty" if not rows and cursor == START else "complete"
    return events, nxt, len(rows) - len(events), status


def _local(folder: Path):
    if folder.drive.startswith("\\\\") or any(
        p.is_symlink() or p.is_junction() for p in (*folder.absolute().parents, folder)
    ):
        raise ValueError("Expected a local funding folder")
    return folder.resolve()


class _Cache:
    def __init__(self, folder: Path, conn=None):
        self.folder = _local(folder)
        self.raw = _local(folder / "raw")
        self.conn = conn
        if conn is not None and not self.raw.exists():
            self.raw.mkdir(parents=True)
        self.used = 0
        for directory in (self.folder, self.raw):
            for path in directory.iterdir():
                if path == self.raw:
                    continue
                if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                    raise ValueError("Unsafe funding cache")
                self.used += path.stat().st_size
                if self.used > MAX_BYTES:
                    raise ValueError("Funding cache exceeds budget")
        self.log = self.folder / "requests.log"
        self.calls = self.log.stat().st_size if self.log.exists() else 0
        if self.calls and spot._read(self.log, MAX_CALLS) != b"." * self.calls:
            raise ValueError("Invalid funding request log")
        self.last = time.monotonic() if self.calls else 0.0

    def check_inventory(self, files):
        expected = set()
        for info in files.values():
            for name in info["hashes"]:
                if name in expected:
                    raise ValueError("Repeated funding page name")
                expected.update((name, Path(name).with_suffix(".sha256").name))
        if expected != {path.name for path in self.raw.iterdir()}:
            raise ValueError("Missing or unexpected funding page")

    def save(self, path: Path, body: bytes):
        if self.conn is None or self.used + len(body) > MAX_BYTES:
            raise ValueError("Funding write disabled or over budget")
        with path.open("xb") as stream:
            stream.write(body)
        self.used += len(body)

    def request(self, symbol, cursor):
        # Binance USD-M fundingRate shares 500 calls/5 min/IP with fundingInfo
        # for limit <= 200. One serial request per second leaves headroom.
        params = urlencode(
            {"symbol": symbol, "startTime": cursor, "endTime": STOP - 1, "limit": LIMIT}
        )
        for attempt in range(3):
            if self.conn is None or self.calls >= MAX_CALLS or LIMIT > 200:
                raise ValueError("Funding request disabled or over budget")
            room = min(MAX_PAGE, MAX_BYTES - self.used - 66)
            if room < 1:
                raise ValueError("Funding byte budget exhausted")
            delay = self.last + 1.0 - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            # Persist one byte per attempt to keep the cap across resumptions.
            with self.log.open("ab") as log:
                log.write(b".")
            self.calls += 1
            self.used += 1
            self.last = time.monotonic()
            try:
                self.conn.request("GET", PATH + "?" + params)
                with self.conn.getresponse() as response:
                    if response.status not in (200, 400):
                        raise ValueError(f"Funding stopped at HTTP {response.status}")
                    body = response.read(room + 1)
                    if len(body) > room or response.length:
                        raise ValueError("Oversized or short funding response")
                    if (
                        response.status == 400
                        and _page(body, symbol, cursor)[3] != "unsupported"
                    ):
                        raise ValueError("Unexpected funding HTTP 400")
                    return body
            except (http.client.RemoteDisconnected, ConnectionResetError, TimeoutError):
                self.conn.close()
                if attempt == 2:
                    raise
                time.sleep(3 * (attempt + 1))
        raise RuntimeError("Funding retry limit")

    def page(self, symbol, cursor):
        key = hashlib.sha256(symbol.encode()).hexdigest()[:18]
        path = self.raw / f"{key}-{cursor}.json"
        checksum = path.with_suffix(".sha256")
        cached = path.exists() or checksum.exists() or self.conn is None
        data = spot._read(path, MAX_PAGE) if cached else self.request(symbol, cursor)
        digest = hashlib.sha256(data).hexdigest()
        if cached and spot._read(checksum, 64) != digest.encode():
            raise ValueError(f"Changed funding body for {symbol}")
        page = _page(data, symbol, cursor)
        if not cached:
            self.save(path, data)
            self.save(checksum, digest.encode())
        return path.name, digest, page


def _merge(item: History, cache: _Cache):
    symbol, t, rates, marks = item
    if (
        not symbol.isalnum()
        or not symbol.endswith("USDT")
        or t.ndim != 1
        or t.dtype != np.int64
        or rates.shape != t.shape
        or marks.shape != t.shape
        or rates.dtype != np.float64
        or marks.dtype != np.float64
        or not np.isfinite(rates).all()
        or np.any(np.abs(rates) >= 1)
        or np.isinf(marks).any()
        or np.any(marks <= 0)
        or np.any(t[1:] <= t[:-1])
        or np.any(t < funding.START)
        or np.any(t >= funding.END)
    ):
        raise ValueError("Invalid original funding calendar")
    hashes = {}
    rows = []
    cursor, specials = START, 0
    status = ""
    while cursor:
        name, digest, (page, cursor, n_special, status) = cache.page(symbol, cursor)
        hashes[name] = digest
        rows.extend(page)
        specials += n_special
    fresh = tuple(
        np.fromiter((r[j] for r in rows), dtype=dtype, count=len(rows))
        for j, dtype in enumerate((np.int64, np.float64, np.float64))
    )
    times = fresh[0]
    left = t.searchsorted(START)
    right = int(times.searchsorted(funding.END))
    arrays = (t, rates, marks)
    if np.any(times[1:] <= times[:-1]) or not all(
        np.array_equal(a[left:], b[:right], equal_nan=True)
        for a, b in zip(arrays, fresh, strict=True)
    ):
        raise ValueError(f"Conflicting funding overlap for {symbol}")
    added = times[right:]
    joined: History = (
        symbol,
        np.concatenate((t, added)),
        np.concatenate((rates, fresh[1][right:])),
        np.concatenate((marks, fresh[2][right:])),
    )
    info = {
        "hashes": hashes,
        "status": status,
        "overlap": right,
        "added": len(added),
        "special_rows": specials,
        "missing_marks": int(np.isnan(fresh[2][right:]).sum()),
        "days_missing": 21 - len(np.unique((added - funding.END) // DAY)),
        "gaps_over_9h": int(
            (np.diff(np.r_[funding.END, added, STOP]) > funding.MAX_GAP).sum()
        ),
    }
    return joined, info


def _manifest(files):
    return {
        "query": QUERY,
        "original_sha256": funding.SNAPSHOT[0],
        "seam_ms": funding.END,
        "files": files,
    }


def capture(original: Path, folder: Path):
    original, folder = _local(original), _local(folder)
    if original.is_relative_to(folder) or folder.is_relative_to(original):
        raise ValueError("Separate original and tail folders required")
    files = {}
    with closing(http.client.HTTPSConnection(HOST, timeout=25)) as conn:
        cache = _Cache(folder, conn)
        for item in funding.load_events(original):
            symbol = item[0]
            if symbol in files:
                raise ValueError("Repeated original funding symbol")
            _, files[symbol] = _merge(item, cache)
            if len(files) in (1, 2) or len(files) % 50 == 0:
                print(
                    len(files),
                    "symbols",
                    cache.calls,
                    "requests",
                    cache.used,
                    "bytes",
                    file=sys.stderr,
                    flush=True,
                )
        if len(files) != funding.SNAPSHOT[1]:
            raise ValueError("Incomplete funding universe")
        cache.check_inventory(files)
        manifest = json.dumps(
            _manifest(files), sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
        path = folder / "verified.json"
        if path.exists():
            if spot._read(path, 500_000) != manifest:
                raise ValueError("Changed funding manifest")
        else:
            cache.save(path, manifest)
        return hashlib.sha256(manifest).hexdigest()


def _verified(folder: Path):
    data = spot._read(_local(folder) / "verified.json", 500_000)
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Unpinned funding tail")
    doc = json.loads(data, object_pairs_hook=spot._object)
    files = doc["files"]
    if doc != _manifest(files) or len(files) != funding.SNAPSHOT[1]:
        raise ValueError("Changed funding query or universe")
    return files


def extend(events: Iterable[History], folder: Path) -> Iterator[History]:
    """Yield original histories plus strictly later settlements after checking overlap."""
    files = _verified(folder)
    cache = _Cache(folder)
    cache.check_inventory(files)
    original_count = 0
    for item in events:
        symbol = item[0]
        if symbol not in files:
            raise ValueError("Duplicate or unexpected funding symbol")
        joined, info = _merge(item, cache)
        if info != files.pop(symbol):
            raise ValueError(f"Changed funding history for {symbol}")
        original_count += len(item[1])
        yield joined
    if files or original_count != funding.SNAPSHOT[3]:
        raise ValueError("Incomplete original funding histories")


def verify(original: Path, folder: Path):
    files = _verified(folder)
    count = seam_pairs = 0
    seam_gaps = []
    for symbol, t, _, _ in extend(funding.load_events(original), folder):
        count += len(t)
        first = len(t) - files[symbol]["added"]
        # Clipping each side separately can hide a suspension across midnight.
        if 0 < first < len(t):
            seam_pairs += 1
            if t[first] - t[first - 1] > funding.MAX_GAP:
                seam_gaps.append(symbol)
    return {
        "sha256": PIN,
        "symbols": len(files),
        "with_tail": sum(f["added"] > 0 for f in files.values()),
        "without_tail": sum(f["added"] == 0 for f in files.values()),
        "unsupported": sum(f["status"] == "unsupported" for f in files.values()),
        "all_21_days": sum(f["days_missing"] == 0 for f in files.values()),
        "days_on_partial_symbols": {
            symbol: 21 - f["days_missing"]
            for symbol, f in files.items()
            if f["added"] and f["days_missing"]
        },
        "gaps_on_active_symbols": sum(
            f["gaps_over_9h"] for f in files.values() if f["added"]
        ),
        "with_overlap": sum(f["overlap"] > 0 for f in files.values()),
        "seam_pairs": seam_pairs,
        "seam_gaps_over_9h": seam_gaps,
        "pages": sum(len(f["hashes"]) for f in files.values()),
        "combined": count,
        **{
            k: sum(f[k] for f in files.values())
            for k in (
                "added",
                "overlap",
                "missing_marks",
                "days_missing",
                "gaps_over_9h",
                "special_rows",
            )
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("fetch", "verify"))
    parser.add_argument("original", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.mode == "fetch":
            capture(args.original, args.folder)
        result = verify(args.original, args.folder)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({"ok": True, **result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

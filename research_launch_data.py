"""Resumable, month-by-month archive of public Binance spot 5-minute candles.

python research_launch_data.py fetch ROOT --start 2024-09 --end 2024-12 --workers 8
python research_launch_data.py verify ROOT --start 2024-09 --end 2024-12

Both endpoints are inclusive. Only fetch uses HTTPS. Reuse a dedicated ROOT
across ranges to keep a fixed universe and avoid repeated S3 listings.
"""

import argparse
import calendar
import csv
import hashlib
import http.client
import json
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree

import numpy as np
import pandas as pd

import research_crossspot_data as spot
from research_crossspot_data import PREFIX, AccessStopped, PublicFiles, checked_csv

MONTHS = tuple(
    f"{y}-{m:02d}"
    for y in range(2024, 2027)
    for m in range(1, 13)
    if "2024-09" <= f"{y}-{m:02d}" <= "2026-11"
)
# Stop before public downloads can exhaust the scratch disk.
RESERVE = 1_650_000_000
BUCKET = "/data.binance.vision"
CAT_LIMIT = 1_200_000
HOST = "s3-ap-northeast-1.amazonaws.com"
ERRORS = (*spot.FILE_ERRORS, ElementTree.ParseError, http.client.HTTPException)
FIELDS = spot.FIELDS
RECORDS = {
    13: spot.RECORD,
    16: re.compile(spot.RECORD.pattern.replace(b"{13}", b"{16}"), re.MULTILINE),
}


def _months(start: str, end: str):
    if start not in MONTHS or end not in MONTHS or end < start:
        raise ValueError("expected inclusive months in 2024-09..2026-11")
    return MONTHS[MONTHS.index(start) : MONTHS.index(end) + 1]


def _prefix(symbol: str):
    spot._name(symbol, spot.MONTHS[0])
    return PREFIX + symbol + "/5m/"


def _name(symbol, month):
    _prefix(symbol)
    _months(month, month)
    return f"{symbol}-5m-{month}.zip"


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _safe(p: Path):
    if p.is_symlink() or p.is_junction():
        raise ValueError(f"unsafe archive path {p.name}")
    return p


def _space(root, additional=0):
    if shutil.disk_usage(root).free < RESERVE + additional + 1_000_000:
        raise AccessStopped("disk reserve reached")


def _save(path, data):
    _safe(path)
    _safe(path.with_suffix(path.suffix + ".part"))
    _space(path.parent, len(data))
    spot._write(path, data)


def _json(p, doc):
    _save(
        p,
        json.dumps(
            doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode(),
    )


def _read_json(p):
    return json.loads(spot._read(p, 4_000_000), object_pairs_hook=spot._object)


def _listing(symbol: str, raw: bytes):
    """A truncated, malformed or foreign listing must never mean delisted."""
    return _parse_listing(symbol, raw, _prefix(symbol))


def _parse_listing(symbol: str, raw: bytes, prefix: str):
    """Validate S3 keys against an exact prefix supplied by a pinned reader."""
    doc = ElementTree.fromstring(raw)
    for tag, want in (
        ("Name", "data.binance.vision"),
        ("Prefix", prefix),
        ("IsTruncated", "false"),
    ):
        matches = doc.findall("{*}" + tag)
        if len(matches) != 1 or matches[0].text != want:
            raise ValueError(f"invalid {symbol} catalog {tag}")
    if (
        doc.tag.split("}")[-1] != "ListBucketResult"
        or any(
            len(doc.findall("{*}" + tag)) > 1
            for tag in ("Marker", "NextMarker", "MaxKeys")
        )
        or doc.findtext("{*}Marker")
        or doc.findtext("{*}NextMarker")
        or doc.findall("{*}CommonPrefixes")
    ):
        raise ValueError("incomplete symbol listing")
    entries = doc.findall("{*}Contents")
    if len(entries) > int(doc.findtext("{*}MaxKeys", "1000")):
        raise ValueError("catalog exceeds requested page")
    files = {}
    for entry in entries:
        key = entry.findtext("{*}Key") or ""
        if (
            not key.startswith(prefix)
            or len(entry.findall("{*}Key")) != 1
            or len(entry.findall("{*}Size")) != 1
        ):
            raise ValueError("foreign object in catalog")
        if key == prefix:
            continue
        name = key[len(prefix) :]
        if (
            not re.fullmatch(
                re.escape(symbol) + r"-5m-\d{4}-(?:0[1-9]|1[0-2])\.zip(?:\.CHECKSUM)?",
                name,
            )
            or name in files
        ):
            raise ValueError(f"unsafe or duplicate key for {symbol}")
        size = int(entry.findtext("{*}Size") or "0")
        if not 0 < size <= (512 if name.endswith(".CHECKSUM") else spot.MAX_ZIP):
            raise ValueError(f"invalid size for {name}")
        files[name] = size
    return files


def _index(root, client):
    if not (root / "index.json").exists():
        marker = ""
        i = 0
        while True:
            page = _safe(root / f"page-{i:03d}.xml")
            if page.exists():
                data = spot._read(page, 500_000)
            else:
                suffix = "&marker=" + quote(marker) if marker else ""
                data = client.request(
                    BUCKET + "?delimiter=/&prefix=" + PREFIX + suffix, 500_000
                )
                if not data:
                    raise ValueError("missing S3 page")
            _, marker, _ = spot._page(data, marker)
            if not page.exists():
                _save(page, data)
            if not marker:
                break
            i += 1
        names, pages = spot.index(root, online=False)
        _json(root / "index.json", {"symbols": names, "pages": pages})
    return spot._verified_index(root)


class _Fetch:
    def __init__(self, root):
        self.root = root
        self.client = PublicFiles(HOST)
        self.write = threading.Lock()
        self.pace = threading.Lock()
        self.last = 0.0
        self.started = time.monotonic()

    def request(self, url, limit):
        with self.pace:
            time.sleep(max(0.0, self.last + 0.055 - time.monotonic()))
            if self.client.stop.is_set():
                raise AccessStopped("fetch stopped")
            self.last = time.monotonic()
        data = self.client.request(url, limit)
        if not data:
            raise ValueError(f"missing listed object {url}")
        return data

    def save(self, path, data):
        with self.write:
            _save(path, data)

    def listing(self, symbol):
        prefix = _prefix(symbol)
        path = _safe(self.root / "catalogs" / (symbol + ".xml"))
        cached = path.exists()
        raw = (
            spot._read(path, CAT_LIMIT)
            if cached
            else self.request(BUCKET + "?prefix=" + quote(prefix), CAT_LIMIT)
        )
        files = _listing(symbol, raw)
        if not cached:
            self.save(path, raw)
        return cached, (_digest(raw), files)

    def archive(self, month, symbol, files):
        name = _name(symbol, month)
        url = BUCKET + "/" + quote(_prefix(symbol) + name)
        p = _safe(self.root / month / name)
        checksum = _safe(self.root / month / (name + ".CHECKSUM"))
        cached = p.exists() and checksum.exists()
        manifest = (
            spot._read(checksum, 512)
            if checksum.exists()
            else self.request(url + ".CHECKSUM", 512)
        )
        sha = spot._digest(name, manifest)
        raw = (
            spot._read(p, spot.MAX_ZIP)
            if p.exists()
            else self.request(url, spot.MAX_ZIP)
        )
        if len(raw) != files[name] or len(manifest) != files[name + ".CHECKSUM"]:
            raise ValueError(f"catalog size mismatch {name}")
        checked_csv(name, raw, manifest)
        if not checksum.exists():
            self.save(checksum, manifest)
        if not p.exists():
            self.save(p, raw)
        return cached, sha

    def run(self, pool, stage, names, worker):
        # Signal failures in the worker. A fast executor may start the next
        # queued item before the coordinator observes the failed Future.
        failed = threading.Event()
        skipped = object()

        def guarded(s):
            if failed.is_set():
                return skipped
            try:
                return worker(s)
            except BaseException:
                failed.set()
                raise

        tasks = {pool.submit(guarded, s): s for s in names}
        done = {}
        reused = 0
        try:
            for i, f in enumerate(as_completed(tasks), 1):
                s = tasks[f]
                value = f.result()
                if value is skipped:
                    continue
                cached, result = value
                done[s] = result
                reused += int(cached)
                if i % 25 == 0 or i == len(tasks):
                    elapsed = round(time.monotonic() - self.started)
                    print(
                        stage,
                        i,
                        "/",
                        len(tasks),
                        "reused",
                        reused,
                        elapsed,
                        "s",
                        flush=True,
                    )
        except BaseException:
            self.client.stop.set()
            for job in tasks:
                job.cancel()
            raise
        return done


def _members(inventory, month):
    available = []
    for symbol, (_, files) in inventory.items():
        name = _name(symbol, month)
        if (name in files) != (name + ".CHECKSUM" in files):
            raise ValueError("missing ZIP or checksum in listing: " + name)
        if name in files:
            available.append(symbol)
    return tuple(sorted(available))


def fetch(root: Path, start: str, end: str, workers: int = 8):
    months = _months(start, end)
    if not 1 <= workers <= 8:
        raise ValueError("use 1 to 8 workers")
    _safe(root).mkdir(parents=True, exist_ok=True)
    _space(root)
    _safe(root / "catalogs").mkdir(exist_ok=True)
    job = _Fetch(root)
    names, index_hash = _index(root, job.client)
    print("markets", len(names), "months", start, end, "workers", workers, flush=True)
    counts = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inventory = job.run(pool, "catalogs", names, job.listing)
        manifest = {
            "index_sha256": index_hash,
            "catalogs": {s: v[0] for s, v in inventory.items()},
        }
        index_path = root / "catalogs.json"
        if index_path.exists():
            if _read_json(index_path) != manifest:
                raise ValueError("catalogs changed")
        else:
            _json(index_path, manifest)
        for month in months:
            folder = _safe(root / month)
            folder.mkdir(exist_ok=True)
            members = _members(inventory, month)
            archives = job.run(
                pool,
                month,
                members,
                lambda s, m=month: job.archive(m, s, inventory[s][1]),
            )
            report = {
                "month": month,
                "catalog_sha256": _digest(spot._read(index_path, 4_000_000)),
                "files": archives,
            }
            path = folder / "download.json"
            if path.exists():
                if _read_json(path) != report:
                    raise ValueError(f"changed download manifest for {month}")
            else:
                _json(path, report)
            counts[month] = len(archives)
    return counts


def _inventory(root: Path):
    _safe(root)
    _safe(root / "catalogs")
    names, index_sha = spot._verified_index(root)
    raw = spot._read(root / "catalogs.json", 4_000_000)
    manifest = json.loads(raw, object_pairs_hook=spot._object)
    if manifest["index_sha256"] != index_sha or set(manifest["catalogs"]) != set(names):
        raise ValueError("incomplete catalog")
    inventory = {}
    for symbol in names:
        data = spot._read(root / "catalogs" / (symbol + ".xml"), CAT_LIMIT)
        if _digest(data) != manifest["catalogs"][symbol]:
            raise ValueError("changed symbol catalog")
        inventory[symbol] = ("", _listing(symbol, data))
    return inventory, _digest(raw)


def _catalog(root, month, inventory, catalog_sha):
    _safe(root / month)
    expected = _members(inventory, month)
    doc = _read_json(root / month / "download.json")
    if (
        doc["month"] != month
        or doc["catalog_sha256"] != catalog_sha
        or set(doc["files"]) != set(expected)
    ):
        raise ValueError("incomplete download")
    current = spot._local_files(root / month)
    if current != {
        _name(s, month) + suffix for s in expected for suffix in ("", ".CHECKSUM")
    }:
        raise ValueError("local ZIP inventory mismatch")
    return expected, doc["files"]


def catalog(root: Path, month: str) -> tuple[str, ...]:
    """Return available pairs only after the whole month's inventory is complete."""
    _months(month, month)
    return _catalog(root, month, *_inventory(root))[0]


def _calendar(month):
    # Isolated earlier and daily captures do not extend the main inventory.
    if month not in (
        "2022-07",
        "2022-08",
        "2022-09",
        "2022-10",
        "2022-11",
        "2022-12",
        "2023-01",
        "2023-02",
        "2023-03",
        "2023-11",
        "2023-12",
        "2024-01",
        "2024-02",
        "2024-03",
        "2024-04",
        "2024-05",
        "2024-06",
        "2024-07",
        "2024-08",
        "2026-12",
    ):
        _months(month, month)
    return _utc_grid(month)


def _utc_grid(month: str):
    """Compute bar origins after the study-specific calendar has admitted the month."""
    first = datetime.fromisoformat(month + "-01").replace(tzinfo=UTC)
    return int(first.timestamp()), calendar.monthrange(first.year, first.month)[1] * 288


# The last record in this CSV stopped 74.476438 s into the 5m slot.
# Its exact contents were checked independently against both 1m records.
# Preserve the original archive, never use this partial candle as a full bar.
INCOMPLETE_NOVEMBER = "655b0bdf144cd3d42099321c395ac1fa3d7cfe91db1ce3c29496fd162f2dcd44"


def _parse(
    raw: bytes,
    month: str,
    *,
    terminal: list[int] | None = None,
    duplicates: list[int] | None = None,
    partial: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    return _parse_grid(
        raw,
        month,
        _calendar(month),
        terminal=terminal,
        duplicates=duplicates,
        partial=partial,
    )


def _parse_grid(
    raw: bytes,
    month: str,
    grid: tuple[int, int],
    *,
    gap_after_end: bool = False,
    terminal: list[int] | None = None,
    duplicates: list[int] | None = None,
    partial: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    first, bars = grid
    # The spot archive moved from milliseconds to microseconds in January 2025.
    digits = 13 if month <= "2024-12" else 16
    if raw.find(b",") != digits:
        raise ValueError(f"expected {digits}-digit timestamps in {month}")
    if month == "2026-11" and _digest(raw) == INCOMPLETE_NOVEMBER:
        lines = raw.splitlines()
        last = lines[-1].split(b",")
        if len(lines) != 614 or (last[0], last[6]) != (
            b"1793675100000000",
            b"1793675174476438",
        ):
            raise ValueError("unexpected partial candle")
        if partial is not None:
            partial.append(613)
        raw = b"\n".join(lines[:-1]) + b"\n"
    extra, n = RECORDS[digits].subn(b"", raw)
    # A full archive can contain a repeated block (e.g. SCRTUSDT Feb 2026).
    # Drop exact binary repeats only if this restores a complete clock. Keep
    # first-seen order, then enforce strict timestamps and measures below.
    if not extra and bars < n <= 2 * bars:
        ordered: dict[bytes, int] = {}
        repeated = []
        for line in raw.splitlines():
            if line in ordered:
                repeated.append(ordered[line])
            else:
                ordered[line] = len(ordered)
        if len(ordered) != bars:
            raise ValueError("conflicting duplicates or incomplete calendar")
        if duplicates is not None:
            duplicates.extend(sorted(repeated))
        raw = b"\n".join(ordered) + b"\n"
        n = len(ordered)
    if extra or not 0 < n <= bars:
        raise ValueError("malformed or oversized 5-minute table")
    scale = 1000 if digits == 13 else 1_000_000
    stride = 300 * scale
    frame = pd.read_csv(
        BytesIO(raw),
        header=None,
        engine="c",
        na_filter=False,
        skip_blank_lines=False,
        quoting=csv.QUOTE_NONE,
        dtype={j: np.int64 if j in (0, 6, 8) else np.float64 for j in range(12)},
    )
    opened = frame[0].to_numpy(copy=False)
    closed = frame[6].to_numpy(copy=False)
    elapsed = opened - first * scale
    # Some 2025 series close the last candle before a trading gap at
    # ...999000 microseconds. Report this exact precision change only at a
    # segment end. Preserve the candle, waiting until the later grid boundary.
    span = closed - opened
    gap = np.diff(elapsed, append=bars * stride) > stride
    if gap_after_end:
        # A verified gap can also begin at the next UTC archive boundary.
        gap[-1] = True
    short = (digits == 16) & gap & (span == stride - 1000)
    if terminal is not None:
        terminal.extend((elapsed[short] // stride).tolist())
    if (
        frame.shape != (n, 12)
        or elapsed[0] < 0
        or elapsed[-1] >= bars * stride
        or np.any(elapsed % stride)
        or np.any((span != stride - 1) & ~short)
        or np.any(np.diff(opened) <= 0)
    ):
        raise ValueError("invalid five-minute clock, month or duplicate")
    data = frame.to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(data).all():
        raise ValueError("nonfinite candle")
    values = data[:, [1, 2, 3, 4, 5, 7, 8, 9, 10]]
    op, high, low, close, qty, paid, trades, buy, taker = values.T
    if np.any((low <= 0) | (low > op) | (low > close) | (high < op) | (high < close)):
        raise ValueError("invalid OHLC")
    if np.any(
        (trades < 0)
        | (trades >= 2**53)
        | (qty < 0)
        | (paid < 0)
        | (buy < 0)
        | (taker < 0)
        | (buy > qty)
        | (taker > paid)
        | ((qty == 0) != (trades == 0))
        | ((paid == 0) != (trades == 0))
        | ((buy == 0) != (taker == 0))
        | ((buy == qty) != (taker == paid))
    ):
        raise ValueError("inconsistent volume, turnover or trades")
    # Match the one-minute verifier's allowance for per-trade quote rounding.
    slack = trades * 1e-8 + 8 * np.spacing(paid)
    for amount, turnover in ((qty, paid), (buy, taker), (qty - buy, paid - taker)):
        if np.any(
            (turnover < amount * low - slack) | (turnover > amount * high + slack)
        ):
            raise ValueError("turnover outside candle price range")
    return elapsed // stride, values


def _decode(
    root, symbol, month, digest, *, terminal=None, duplicates=None, partial=None
):
    name = _name(symbol, month)
    folder = _safe(root / month)
    manifest = spot._read(folder / (name + ".CHECKSUM"), 512)
    if digest is not None and spot._digest(name, manifest) != digest:
        raise ValueError(f"checksum differs from download: {name}")
    raw = checked_csv(name, spot._read(folder / name, spot.MAX_ZIP), manifest)
    skipped = []
    observed = _parse(
        raw, month, terminal=terminal, duplicates=duplicates, partial=skipped
    )
    if skipped and symbol != "VELODROMEUSDT":
        raise ValueError("wrong asset for incomplete bar")
    if partial is not None:
        partial.extend(skipped)
    return observed


def read_month(root: Path, symbol: str, month: str) -> tuple[np.ndarray, np.ndarray]:
    """Sparse UTC bar indices and float64 rows in FIELDS order, no filling."""
    _name(symbol, month)
    _safe(root)
    folder = _safe(root / month)
    pin = None
    if (folder / "download.json").exists():
        doc = _read_json(folder / "download.json")
        pin = doc["files"].get(symbol)
        if doc["month"] != month or not pin:
            raise ValueError("symbol absent from monthly download")
    return _decode(root, symbol, month, pin)


def _verify_month(root, month, inventory, catalog_sha):
    symbols, pins = _catalog(root, month, inventory, catalog_sha)
    start, bars = _calendar(month)
    observed = np.zeros(bars, dtype=np.int32)
    zero = np.zeros_like(observed)
    files = {}
    manifest = hashlib.sha256()
    invalid = 0
    for symbol in symbols:
        name = _name(symbol, month)
        sha = pins[symbol]
        try:
            if not re.fullmatch("[0-9a-f]{64}", sha):
                raise ValueError("invalid download hash")
            terminal = []
            duplicates = []
            partial = []
            indices, x = _decode(
                root,
                symbol,
                month,
                sha,
                terminal=terminal,
                duplicates=duplicates,
                partial=partial,
            )
        except ERRORS as exc:
            files[symbol] = {"error": str(exc), "name": name}
            invalid += 1
            continue
        idle = x[:, 4] == 0
        observed[indices] += 1
        zero[indices[idle]] += 1
        left = np.r_[0, indices + 1]
        right = np.r_[indices, bars]
        missing = left < right
        files[symbol] = {
            "name": name,
            "sha256": sha,
            "rows": len(indices),
            "zero_volume_rows": int(idle.sum()),
            "terminal_ms_close": terminal,
            **({"duplicates": duplicates} if duplicates else {}),
            **({"excluded_partial": partial} if partial else {}),
            "gaps": np.column_stack((left[missing], right[missing])).tolist(),
        }
        manifest.update(f"{sha}  {name}\n".encode())
    rows = int(observed.sum())
    return {
        "month": month,
        "ok": bool(symbols) and not invalid,
        "source_timestamp_unit": "ms" if month <= "2024-12" else "us",
        "start_ms": start * 1000,
        "interval_seconds": 300,
        "bars": bars,
        "fields": FIELDS,
        "symbols": list(symbols),
        "absent": sorted(set(inventory) - set(symbols)),
        "symbols_indexed": len(inventory),
        "symbols_available": len(symbols),
        "unverified_files": invalid,
        "unverified_rows": invalid * bars,
        "rows": rows,
        "zero_volume_rows": int(zero.sum()),
        "gap_rows": (len(symbols) - invalid) * bars - rows,
        "missing_rows": len(inventory) * bars - rows,
        "absent_rows": (len(inventory) - len(symbols)) * bars,
        "manifest_sha256": manifest.hexdigest(),
        "catalog_sha256": catalog_sha,
        "download_sha256": _digest(
            spot._read(root / month / "download.json", 4_000_000)
        ),
        "coverage": {
            "observed": observed.tolist(),
            "zero_volume": zero.tolist(),
            "missing": (len(inventory) - observed).tolist(),
        },
        "files": files,
    }


def verify(root: Path, start: str, end: str):
    """Offline audit; report gaps as half-open [first, stop) UTC bar indices."""
    months = _months(start, end)
    _safe(root)
    try:
        inventory, catalog_sha = _inventory(root)
    except (*ERRORS, TypeError, KeyError) as exc:
        for month in months:
            previous = _safe(root / month) / "verification.json"
            if previous.is_file():
                _json(previous, {"month": month, "ok": False, "error": str(exc)})
        raise
    result = {}
    for month in months:
        directory = _safe(root / month)
        try:
            report = _verify_month(root, month, inventory, catalog_sha)
        except (*ERRORS, TypeError, KeyError) as exc:
            report = {"month": month, "ok": False, "error": str(exc)}
        if directory.is_dir():
            _json(directory / "verification.json", report)
        summary = {
            k: v
            for k, v in report.items()
            if k not in {"coverage", "symbols", "absent", "fields", "files"}
        }
        result[month] = summary
        print(json.dumps(summary), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            print(json.dumps(fetch(args.root, args.start, args.end, args.workers)))
        else:
            result = verify(args.root, args.start, args.end)
            return int(not all(row["ok"] for row in result.values()))
    except (*ERRORS, KeyError, TypeError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

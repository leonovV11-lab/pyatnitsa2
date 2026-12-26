"""Historical Binance spot USDT minutes, [2024-09-01, 2024-12-01) UTC.

python research_crossspot_data.py download PATH
python research_crossspot_data.py verify PATH

PATH must be a dedicated data directory. Download saves the public S3 index
or checks a saved index, then fetches checksums and monthly ZIPs. Verify
requires a complete download.json and writes verification.json offline.
Exit 0 permits confirmed absences and minute gaps, but no unverified files.
No current listing, credentials, order endpoints or price interpolation.
"""

import argparse
import csv
import hashlib
import http.client
import json
import re
import shutil
import sys
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

PREFIX = "data/spot/monthly/klines/"
MONTHS = ("2024-09", "2024-10", "2024-11")
MINUTES = 91 * 1440
START_MS = 1725148800000
EDGES = (0, 30 * 1440, 61 * 1440, MINUTES)
FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_base",
    "taker_quote",
)
MAX_ZIP = 8_000_000
MAX_CSV = 24_000_000
BUDGET = 7_500_000_000
FILE_ERRORS = (OSError, BadZipFile, ValueError, RuntimeError, EOFError, zlib.error)
# Enforce integer timestamps and counts before floating-point conversion. CSV
# parsing still validates each decimal. Match whole records, including CRLF.
RECORD = re.compile(
    rb"^[0-9]{13},(?:[0-9.]+,){5}[0-9]{13},[0-9.]+,[0-9]+,(?:[0-9.]+,){2}[0-9.]+(?:\r?\n|\Z)",
    re.MULTILINE,
)


def _name(symbol: str, month: str, *, december: bool = False) -> str:
    if (
        not symbol.isalnum()
        or not symbol.endswith("USDT")
        or len(symbol) <= 4
        or month not in (("2024-12",) if december else MONTHS)
    ):
        raise ValueError("Invalid spot pair or month")
    return f"{symbol}-1m-{month}.zip"


def _write(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def _json(path: Path, data):
    _write(
        path, json.dumps(data, ensure_ascii=False, sort_keys=True, indent=1).encode()
    )


def _read(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError(f"Missing or unsafe file {path.name}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Oversized file {path.name}")
    return data


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


class AccessStopped(RuntimeError):
    pass


class PublicFiles:
    """One persistent, certificate-checked HTTPS connection per worker."""

    def __init__(self, host="data.binance.vision"):
        self.host = host
        self.local = threading.local()
        self.stop = threading.Event()

    def request(self, path, limit, *, head=False):
        for attempt in range(4):
            if self.stop.is_set():
                raise AccessStopped("stopped")
            conn = getattr(self.local, "conn", None)
            if conn is None:
                conn = self.local.conn = http.client.HTTPSConnection(
                    self.host, timeout=25
                )
            try:
                conn.request("HEAD" if head else "GET", path)
                with conn.getresponse() as response:
                    if response.status in (401, 403, 418, 429):
                        self.stop.set()
                        raise AccessStopped(f"HTTP {response.status}")
                    if response.status == 404:
                        response.read(4096)
                        return None
                    if response.status != 200:
                        raise OSError(f"HTTP {response.status}")
                    body = response.read(limit + 1)
                    if len(body) > limit:
                        raise ValueError("Oversized response")
                    if response.length:
                        raise OSError("Short response")
                    return body
            except (http.client.HTTPException, OSError):
                conn.close()
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("Retry limit")


def _page(content: bytes, marker: str):
    root = ElementTree.fromstring(content)
    flag = root.findtext("{*}IsTruncated")
    fields = (
        "Name",
        "Prefix",
        "Marker",
        "Delimiter",
        "IsTruncated",
        "NextMarker",
        "MaxKeys",
    )
    if any(len(root.findall("{*}" + key)) > 1 for key in fields):
        raise ValueError("Duplicate S3 page metadata")
    if (
        root.tag.split("}")[-1] != "ListBucketResult"
        or root.findtext("{*}Name") != "data.binance.vision"
        or root.findtext("{*}Prefix") != PREFIX
        or root.findtext("{*}Marker") != marker
        or root.findtext("{*}Delimiter") != "/"
        or flag not in ("true", "false")
    ):
        raise ValueError("Unexpected S3 page")
    entries = [el.text or "" for el in root.findall("{*}CommonPrefixes/{*}Prefix")]
    if (
        not entries
        or len(entries) != len(root.findall("{*}CommonPrefixes"))
        or entries != sorted(set(entries))
        or entries[0] <= marker
        or any(
            not key.startswith(PREFIX)
            or not key.endswith("/")
            or not key[len(PREFIX) : -1].isalnum()
            for key in entries
        )
    ):
        raise ValueError("Unexpected S3 prefix order")
    size = root.findtext("{*}MaxKeys")
    if size is not None and (
        len(entries) > int(size) or (flag == "true" and len(entries) != int(size))
    ):
        raise ValueError("Incomplete S3 page")
    next_marker = root.findtext("{*}NextMarker")
    if (flag == "true" and next_marker != entries[-1]) or (
        flag == "false" and next_marker
    ):
        raise ValueError("Incomplete S3 pagination")
    names = [key[len(PREFIX) : -1] for key in entries if key.endswith("USDT/")]
    for name in names:
        _name(name, MONTHS[0])
    return names, next_marker, len(entries)


def index(root: Path, *, online: bool):
    files = PublicFiles("s3-ap-northeast-1.amazonaws.com")
    marker = ""
    names = []
    pages = []
    while True:
        page = root / f"page-{len(pages):03d}.xml"
        if online:
            suffix = "&marker=" + quote(marker) if marker else ""
            data = files.request(
                "/data.binance.vision?delimiter=/&prefix=" + PREFIX + suffix, 500_000
            )
            if not data:
                raise ValueError("Missing S3 page")
        else:
            data = _read(page, 500_000)
        rows, marker, count = _page(data, marker)
        if online:
            _write(page, data)
        pages.append(
            {
                "prefixes": count,
                "usdt": len(rows),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
        names.extend(rows)
        if not marker:
            break
    if not names or len({s.casefold() for s in names}) != len(names):
        raise ValueError("Empty index or ambiguous filenames")
    if {p.name for p in root.glob("page-*.xml")} != {
        f"page-{i:03d}.xml" for i in range(len(pages))
    }:
        raise ValueError("Unexpected S3 index page")
    return names, pages


def _verified_index(root: Path) -> tuple[tuple[str, ...], str]:
    raw = _read(root / "index.json", 2_000_000)
    names, pages = index(root, online=False)
    if json.loads(raw, object_pairs_hook=_object) != {"symbols": names, "pages": pages}:
        raise ValueError("Index differs from saved S3 pages")
    return tuple(names), hashlib.sha256(raw).hexdigest()


def _digest(name: str, checksum: bytes):
    match = re.fullmatch(
        rb"([0-9a-fA-F]{64})[ \t]+\*?" + re.escape(name.encode()) + rb"\r?\n?", checksum
    )
    if not match:
        raise ValueError("Wrong checksum filename or format")
    return match[1].decode().lower()


def checked_csv(name: str, body: bytes, checksum: bytes) -> bytes:
    if len(body) > MAX_ZIP or hashlib.sha256(body).hexdigest() != _digest(
        name, checksum
    ):
        raise ValueError("Invalid ZIP size or SHA-256")
    with ZipFile(BytesIO(body)) as z:
        if z.namelist() != [name[:-3] + "csv"]:
            raise ValueError("Unexpected member")
        info = z.infolist()[0]
        if (
            info.orig_filename != info.filename
            or info.flag_bits & 1
            or not 0 < info.file_size <= MAX_CSV
        ):
            raise ValueError("Unsafe ZIP member")
        # Reading the full member verifies its CRC without extracting it.
        return z.read(info)


class Download:
    def __init__(self, root: Path):
        self.root = root
        self.client = PublicFiles("s3-ap-northeast-1.amazonaws.com")
        self.lock = threading.Lock()
        self.used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())

    def one(self, symbol: str, month: str, *, december: bool = False) -> str:
        name = _name(symbol, month, december=december)
        path = self.root / name
        manifest = self.root / (name + ".CHECKSUM")
        if path.exists() and manifest.exists():
            checked_csv(name, _read(path, MAX_ZIP), _read(manifest, 512))
            return "available"
        url = "/data.binance.vision/" + quote(f"{PREFIX}{symbol}/1m/{name}")
        checksum = self.client.request(url + ".CHECKSUM", 512)
        if checksum is None:
            return (
                "absent"
                if self.client.request(url, 0, head=True) is None
                else "missing_manifest"
            )
        _digest(name, checksum)
        body = self.client.request(url, MAX_ZIP)
        if body is None:
            return "missing_zip"
        checked_csv(name, body, checksum)
        with self.lock:
            size = len(body) + len(checksum)
            if (
                self.used + size > BUDGET - 20_000_000
                or shutil.disk_usage(self.root).free < 1_000_000_000 + size
            ):
                self.client.stop.set()
                raise AccessStopped("disk limit")
            _write(manifest, checksum)
            _write(path, body)
            self.used += size
        return "available"


def download(root: Path, workers: int = 6, *, december: bool = False):
    months = ("2024-12",) if december else MONTHS
    root.mkdir(parents=True, exist_ok=True)
    if (root / "index.json").exists() or any(root.glob("page-*.xml")):
        names, _ = _verified_index(root)
    else:
        names, pages = index(root, online=True)
        _json(root / "index.json", {"symbols": names, "pages": pages})
    job = Download(root)
    status = {}
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {
            pool.submit(job.one, s, m, december=december): _name(
                s, m, december=december
            )
            for s in names
            for m in months
        }
        for future in as_completed(tasks):
            try:
                value = future.result()
            except (*FILE_ERRORS, http.client.HTTPException) as exc:
                value = f"{type(exc).__name__}: {exc}"
            status[tasks[future]] = value
            if len(status) % 50 == 0 or len(status) == len(tasks):
                _json(root / "download.json", status)
                print(
                    len(status),
                    "/",
                    len(tasks),
                    Counter(status.values()).most_common(5),
                    job.used,
                    "bytes",
                    round(time.monotonic() - started),
                    "s",
                    flush=True,
                )
    return status


def _local_files(root: Path) -> set[str]:
    return {
        p.name
        for p in root.iterdir()
        if p.name.casefold().endswith((".zip", ".zip.checksum"))
    }


def symbols(root: Path) -> tuple[str, ...]:
    """Locally represented pairs, even when only part of the period is present."""
    local = _local_files(root)
    found = set()
    for filename in local:
        name = filename.removesuffix(".CHECKSUM")
        symbol, _, suffix = name.partition("-1m-")
        if name != _name(symbol, suffix.removesuffix(".zip")):
            raise ValueError(f"Invalid archive name {filename}")
        if name not in local or name + ".CHECKSUM" not in local:
            raise ValueError(f"Incomplete archive pair {name}")
        found.add(symbol)
    if (root / "index.json").exists():
        indexed, _ = _verified_index(root)
        if found.difference(indexed):
            raise ValueError("Archive outside the S3 index")
        return tuple(s for s in indexed if s in found)
    return tuple(sorted(found))


def _parse(raw: bytes, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse one Binance CSV without converting invalid rows to missing observations."""
    remainder, records = RECORD.subn(b"", raw)
    if remainder or not 0 < records <= stop - start:
        raise ValueError("Malformed or oversized candle table")
    frame = pd.read_csv(
        BytesIO(raw),
        header=None,
        engine="c",
        dtype=np.float64,
        quoting=csv.QUOTE_NONE,
        skip_blank_lines=False,
        na_filter=False,
    )
    data = frame.to_numpy(copy=False)
    if data.shape != (records, 12) or not np.isfinite(data).all():
        raise ValueError("Expected 12 finite fields per candle")
    opened, op, high, low, close, volume, ended, turnover, trades, buy, buy_quote, _ = (
        data.T
    )
    if (
        opened[0] < START_MS + start * 60000
        or opened[-1] >= START_MS + stop * 60000
        or np.any(opened % 60000)
        or np.any(ended != opened + 59999)
        or np.any(np.diff(opened) <= 0)
    ):
        raise ValueError("Invalid, duplicated or unordered candle times")
    if np.any((low <= 0) | (low > op) | (low > close) | (high < op) | (high < close)):
        raise ValueError("Invalid OHLC range")
    if np.any((trades < 0) | (trades >= 2**53) | (trades != np.floor(trades))):
        raise ValueError("Invalid trade count")
    if np.any(
        (volume < 0)
        | (turnover < 0)
        | (buy < 0)
        | (buy_quote < 0)
        | (buy > volume)
        | (buy_quote > turnover)
        | ((volume == 0) != (trades == 0))
        | ((turnover == 0) != (trades == 0))
        | ((buy == 0) != (buy_quote == 0))
        | ((buy == volume) != (buy_quote == turnover))
    ):
        raise ValueError("Inconsistent volumes, trade count or taker buys")
    # USDT quote amounts may be rounded per trade to eight decimal places.
    slack = trades * 1e-8 + 8 * np.spacing(turnover)
    for qty, paid in (
        (volume, turnover),
        (buy, buy_quote),
        (volume - buy, turnover - buy_quote),
    ):
        if np.any((paid < low * qty - slack) | (paid > high * qty + slack)):
            raise ValueError("Quote turnover outside traded price range")
    minute = (opened.astype(np.int64) - START_MS) // 60000
    return minute, data[:, [1, 2, 3, 4, 5, 7, 8, 9, 10]]


def _month(root: Path, name: str, i: int) -> tuple[np.ndarray, np.ndarray, str]:
    manifest = _read(root / (name + ".CHECKSUM"), 512)
    raw = checked_csv(name, _read(root / name, MAX_ZIP), manifest)
    minutes, values = _parse(raw, EDGES[i], EDGES[i + 1])
    return minutes, values, _digest(name, manifest)


def load_asset(root: Path, symbol: str) -> np.ndarray:
    """Return 91 UTC days of minutes in FIELDS order, retaining all gaps as NaN."""
    grid = np.full((MINUTES, len(FIELDS)), np.nan, dtype=np.float64)
    for i, month in enumerate(MONTHS):
        name = _name(symbol, month)
        if not (root / name).exists() and not (root / (name + ".CHECKSUM")).exists():
            continue
        minutes, values, _ = _month(root, name, i)
        grid[minutes] = values
    return grid


def _gaps(minutes: np.ndarray, i: int) -> list[list[int]]:
    # Half-open intervals on the full UTC grid, including leading and trailing gaps.
    starts = np.r_[EDGES[i], minutes + 1]
    stops = np.r_[minutes, EDGES[i + 1]]
    missing = stops > starts
    return np.column_stack((starts[missing], stops[missing])).tolist()


def verify(root: Path) -> dict:
    """Check completed downloads offline. Coverage uses every indexed symbol.

    Gap intervals [start, stop) count UTC minutes from START_MS. Unavailable
    months are separate from these gaps. The manifest hashes UTF-8 sha256sum
    lines for valid ZIPs in index order, oldest month first within each pair.
    """
    names, index_hash = _verified_index(root)
    raw = _read(root / "download.json", 4_000_000)
    status = json.loads(raw, object_pairs_hook=_object)
    expected = {_name(s, m) for s in names for m in MONTHS}
    if (
        not isinstance(status, dict)
        or set(status) != expected
        or not all(isinstance(v, str) for v in status.values())
    ):
        raise ValueError("Incomplete or invalid download.json")
    local = _local_files(root)
    if local - expected - {name + ".CHECKSUM" for name in expected}:
        raise ValueError("Archive outside the S3 index")

    observed = np.zeros(MINUTES, dtype=np.int32)
    zero = np.zeros_like(observed)
    files = {}
    available = set()
    manifest = hashlib.sha256()
    gaps = absent = unverified = 0
    for symbol in names:
        for i, month in enumerate(MONTHS):
            name = _name(symbol, month)
            result = status[name]
            total = EDGES[i + 1] - EDGES[i]
            if result == "available":
                try:
                    minutes, values, digest = _month(root, name, i)
                except FILE_ERRORS as exc:
                    files[name] = {"status": "invalid", "error": str(exc)}
                    unverified += total
                    continue
                empty = values[:, 4] == 0
                observed[minutes] += 1
                zero[minutes[empty]] += 1
                available.add(symbol)
                manifest.update(f"{digest}  {name}\n".encode())
                gaps += total - len(minutes)
                files[name] = {
                    "status": "available",
                    "sha256": digest,
                    "rows": len(minutes),
                    "zero_volume_rows": int(empty.sum()),
                    "gaps": _gaps(minutes, i),
                }
            elif (
                result == "absent"
                and name not in local
                and name + ".CHECKSUM" not in local
            ):
                files[name] = {"status": "absent"}
                absent += total
            else:
                unverified += total
                if result == "absent":
                    files[name] = {
                        "status": "invalid",
                        "error": "Reported absent but present locally",
                    }
                elif result in ("missing_manifest", "missing_zip"):
                    files[name] = {"status": result}
                else:
                    files[name] = {"status": "unverified", "error": result}

    counts = Counter(file["status"] for file in files.values())
    report = {
        "ok": bool(available) and unverified == 0,
        "index_sha256": index_hash,
        "download_sha256": hashlib.sha256(raw).hexdigest(),
        "manifest_sha256": manifest.hexdigest(),
        "symbols_indexed": len(names),
        "symbols_available": len(available),
        "minutes": MINUTES,
        "start_ms": START_MS,
        "rows": int(observed.sum()),
        "zero_volume_rows": int(zero.sum()),
        "missing_rows": gaps + absent + unverified,
        "gap_rows": gaps,
        "absent_rows": absent,
        "unverified_rows": unverified,
        "coverage": {
            "observed": observed.tolist(),
            "missing": (len(names) - observed).tolist(),
            "zero_volume": zero.tolist(),
        },
        "file_counts": dict(counts),
        "files": files,
    }
    _write(
        root / "verification.json",
        json.dumps(report, ensure_ascii=False, separators=(",", ":")).encode(),
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("download", "verify"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            counts = Counter(download(args.root).values())
            return int(
                not counts["available"] or bool(set(counts) - {"available", "absent"})
            )
        report = verify(args.root)
        print(
            json.dumps(
                {k: v for k, v in report.items() if k not in ("files", "coverage")}
            )
        )
        return int(not report["ok"])
    except (*FILE_ERRORS, ElementTree.ParseError, http.client.HTTPException) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        previous = args.root / "verification.json"
        if args.command == "verify" and previous.is_file():
            try:
                _json(previous, {"ok": False, "error": str(exc)})
            except OSError as write_error:
                print(
                    f"Cannot invalidate previous verification: {write_error}",
                    file=sys.stderr,
                )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

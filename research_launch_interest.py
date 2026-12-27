"""Pinned Binance USD-M futures metrics, BTCUSDT and ETHUSDT, UTC calendar.

python research_launch_interest.py fetch ROOT --workers 6
python research_launch_interest.py verify ROOT
python research_launch_interest.py fetch-extra TAIL --seed ROOT
python research_launch_interest.py verify-extra TAIL

Only the two fetch commands permit public S3 requests. ROOT and TAIL are
separate local directories. Optional --seed reuses the two public listings.
The matrix preserves create_time as written. It is not a publication time.
See https://github.com/binance/binance-public-data/issues/491 for reports of
changing label semantics. No timestamp adjustment or imputation is applied.
The June 25 and November 16 boundaries cannot be interpreted from labels
alone. Backtests must apply their own conservative availability delay.
load(ROOT, symbol) and load_extra(TAIL, symbol) recheck the pinned arrays.
Run the matching verify command for a full replay of the raw ZIP files.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from io import BytesIO
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np

import research_crossspot_data as spot
import research_launch_daily as public
import research_launch_data as launch

SYMBOLS = ("BTCUSDT", "ETHUSDT")
FIRST, LAST = date(2024, 9, 1), date(2026, 12, 21)
DAYS = tuple(
    (FIRST + timedelta(days=i)).isoformat() for i in range((LAST - FIRST).days + 1)
)
TAIL = tuple(f"2026-12-{i}" for i in range(22, 27))
FIELDS = (
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)
HEADER = ("create_time", "symbol", *FIELDS)
PREFIX = "data/futures/um/daily/metrics/"
SOURCE = "https://" + launch.HOST + launch.BUCKET
LIMIT = 60_000_000
TAIL_LIMIT = 1_000_000
RESERVE = 1 << 30
MAX_ZIP = 100_000
MAX_CSV = 200_000
MAX_XML = 100_000


def _blocks(size):
    # Budget space for small sidecars as separate 4 KiB filesystem blocks.
    return ((size + 4095) // 4096) * 4096


class _Job(launch._Fetch):
    def __init__(self, root, *, extra=False):
        super().__init__(root)
        sizes = [p.stat().st_size for p in root.rglob("*") if launch._safe(p).is_file()]
        self.size = sum(sizes)
        self.allocated = sum(map(_blocks, sizes))
        self.limit = TAIL_LIMIT if extra else LIMIT - TAIL_LIMIT
        self.check()

    def check(self, additional=0):
        needed = _blocks(additional)
        if (
            self.allocated + needed > self.limit
            or shutil.disk_usage(self.root).free < RESERVE + needed
        ):
            raise spot.AccessStopped("disk reserve or interest capture limit")

    def request(self, url, limit):
        self.check(limit)
        return super().request(url, limit)

    def save(self, path, data):
        with self.write:
            self.check(len(data))
            part = launch._safe(path.with_suffix(path.suffix + ".part"))
            if launch._safe(path).exists() or part.exists():
                raise ValueError(f"refusing to overwrite {path.name}")
            with part.open("xb") as stream:
                stream.write(data)
            part.replace(path)
            self.size += len(data)
            self.allocated += _blocks(len(data))


def _name(symbol, day):
    if symbol not in SYMBOLS or (day not in DAYS and day not in TAIL):
        raise ValueError("invalid symbol or day")
    return f"{symbol}-metrics-{day}.zip"


def _listing(root, symbol, month, job, requested):
    prefix = f"{PREFIX}{symbol}/{symbol}-metrics-{month}-"
    path = root / "catalogs" / f"{symbol}-{month}.xml"
    url = "?prefix=" + quote(prefix)
    cached, data = public._obtain(path, url, MAX_XML, job)
    entries, _ = public._xml(data, prefix, "")
    previous = ""
    sizes = {}
    pattern = re.compile(re.escape(prefix) + r"([0-9]{2})\.zip(\.CHECKSUM)?")
    for item in entries:
        key = item.findtext("{*}Key") or ""
        match = pattern.fullmatch(key)
        if (
            not match
            or key <= previous
            or len(item.findall("{*}Key")) != 1
            or len(item.findall("{*}Size")) != 1
        ):
            raise ValueError("invalid metrics listing")
        previous = key
        day = date.fromisoformat(f"{month}-{match[1]}").isoformat()
        size = int(item.findtext("{*}Size") or "0")
        if not 0 < size <= (512 if match[2] else MAX_ZIP):
            raise ValueError(f"invalid listed size {key}")
        if day in requested:
            sizes[day, bool(match[2])] = size
    days = sorted({d for d, _ in sizes})
    if len(sizes) != 2 * len(days):
        raise ValueError("missing ZIP or checksum in metrics listing")
    if not cached:
        job.save(path, data)
    return {"url": SOURCE + url, "sha256": launch._digest(data)}, [
        (symbol, d, sizes[d, False], sizes[d, True]) for d in days
    ]


def _inventory(root, job=None, *, extra=False):
    days = TAIL if extra else DAYS
    catalogs = launch._safe(root / "catalogs")
    if job is not None:
        catalogs.mkdir(exist_ok=True)
    pages = {}
    targets = []
    absent = {}
    for symbol in SYMBOLS:
        folder = launch._safe(root / symbol)
        if job is not None:
            folder.mkdir(exist_ok=True)
        for month in sorted({d[:7] for d in days}):
            page, items = _listing(root, symbol, month, job, days)
            pages[f"{symbol}-{month}.xml"] = page
            targets.extend(items)
        found = {d for s, d, _, _ in targets if s == symbol}
        if not found:
            raise ValueError(f"no listed archives for {symbol}")
        absent[symbol] = sorted(set(days) - found)
    if {p.name for p in catalogs.iterdir()} != set(pages):
        raise ValueError("unexpected metrics listings")
    doc = {"first": days[0], "last": days[-1], "pages": pages, "absent": absent}
    return targets, public._pin(root / "catalogs.json", doc, job), absent


def _archive(root, target, job=None, pin=None):
    symbol, day, zsize, csize = target
    name = _name(symbol, day)
    url = f"/{PREFIX}{symbol}/{name}"
    path = root / symbol / name
    checksum = path.with_suffix(".zip.CHECKSUM")
    c, manifest = public._obtain(checksum, url + ".CHECKSUM", csize, job)
    digest = spot._digest(name, manifest)
    meta = {
        "url": SOURCE + url,
        "sha256": digest,
        "checksum_sha256": launch._digest(manifest),
    }
    if len(manifest) != csize or pin is not None and meta != pin:
        raise ValueError(f"changed checksum {name}")
    z, data = public._obtain(path, url, zsize, job)
    if len(data) != zsize or launch._digest(data) != digest:
        raise ValueError(f"wrong metrics ZIP size or SHA-256 {name}")
    with ZipFile(BytesIO(data)) as archive:
        if any(f.file_size > MAX_CSV for f in archive.infolist()):
            raise ValueError(f"oversized CSV {name}")
    raw = spot.checked_csv(name, data, manifest)
    if raw.partition(b"\n")[0].rstrip(b"\r") != ",".join(HEADER).encode():
        raise ValueError(f"unexpected CSV header {name}")
    if job is not None:
        if not c:
            job.save(checksum, manifest)
        if not z:
            job.save(path, data)
    return c and z, meta, raw


def _download(root, targets, catalog_sha):
    path = launch._safe(root / "download.json")
    pins = launch._read_json(path)["files"]
    if (
        not isinstance(pins, dict)
        or set(pins) != {_name(s, d) for s, d, _, _ in targets}
        or not all(isinstance(v, dict) for v in pins.values())
    ):
        raise ValueError("missing archive pins")
    return pins, public._pin(path, {"catalog_sha256": catalog_sha, "files": pins}, None)


def _seed(root, source, job):
    # Copy only previously pinned listing pages. No primary data are shared.
    _inventory(source)
    target = launch._safe(root / "catalogs")
    target.mkdir(exist_ok=True)
    for symbol in SYMBOLS:
        name = f"{symbol}-{TAIL[0][:7]}.xml"
        page = spot._read(source / "catalogs" / name, MAX_XML)
        dest = launch._safe(target / name)
        if not dest.exists():
            job.save(dest, page)
        elif spot._read(dest, MAX_XML) != page:
            raise ValueError("changed seed listing")


def fetch(root: Path, workers: int = 6, *, extra=False, seed: Path | None = None):
    if not 1 <= workers <= 8:
        raise ValueError("use 1 to 8 workers")
    root = public._base(root)
    if seed is not None:
        seed = public._base(seed)
        if not extra or seed.is_relative_to(root) or root.is_relative_to(seed):
            raise ValueError("seed must be a separate source for fetch-extra")
    root.mkdir(parents=True, exist_ok=True)
    catalog = launch._safe(root / "catalogs.json")
    if catalog.exists():
        doc = launch._read_json(catalog)
        days = TAIL if extra else DAYS
        if doc["first"] != days[0] or doc["last"] != days[-1]:
            raise ValueError("wrong metrics capture directory")
    elif (root / "download.json").exists() or (root / "verification.json").exists():
        raise ValueError("missing pinned metrics catalog")
    job = _Job(root, extra=extra)
    if seed is not None:
        _seed(root, seed, job)
    targets, catalog_sha, absent = _inventory(root, job, extra=extra)
    remaining = sum(
        _blocks(n)
        for s, d, z, c in targets
        for suffix, n in (("", z), (".CHECKSUM", c))
        if not (root / s / (_name(s, d) + suffix)).exists()
    )
    job.check(remaining)
    pins = {}
    if launch._safe(root / "download.json").exists():
        pins, _ = _download(root, targets, catalog_sha)
    print(
        "listed",
        len(targets),
        "remaining reserved bytes",
        remaining,
        "absent",
        absent,
        flush=True,
    )

    def get(target):
        return _archive(root, target, job, pins.get(_name(*target[:2])))[:2]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        done = job.run(pool, "metrics", targets, get)
    files = {_name(s, d): v for (s, d, _, _), v in done.items()}
    public._pin(
        root / "download.json", {"catalog_sha256": catalog_sha, "files": files}, job
    )
    return {"archives": len(targets), "bytes": job.size}


_NUMBER = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_MISSING = {b"", b"nan", b"null", b"na", b"n/a", b"none"}


def _epoch(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp())


def _records(raw, symbol, day):
    lines = raw.splitlines()
    if (
        len(raw) > MAX_CSV
        or not 2 <= len(lines) <= 577
        or lines[0] != ",".join(HEADER).encode()
    ):
        raise ValueError("invalid metrics table")
    begin = _epoch(day)
    for line in lines[1:]:
        if len(line) > 640 or line.count(b",") != 7:
            raise ValueError("wrong number of metrics fields")
        ts, name, payload = line.split(b",", 2)
        if name != symbol.encode() or not re.fullmatch(
            rb"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}", ts
        ):
            raise ValueError("invalid symbol or create_time")
        stamp = _epoch(ts.decode("ascii"))
        # Permit the next 00:00 as an end-labelled interval. Preserve off-grid
        # seconds exactly. Never infer an observation time from row order.
        if not begin <= stamp <= begin + 86400:
            raise ValueError(f"wrong metrics day {day}")
        yield stamp, day, payload


def _values(payload, missing, invalid, zeros):
    values = []
    for j, field in enumerate(payload.split(b",")):
        field = field.strip()
        v = math.nan
        if field.lower() in _MISSING:
            missing[j] += 1
        else:
            if len(field) <= 64 and _NUMBER.fullmatch(field):
                v = float(field)
            if v == 0:
                zeros[j] += 1
            # Zero OI or notional on these two contracts is treated as an
            # unavailable observation. Zero ratios may be genuine observations.
            if not math.isfinite(v) or v < 0 or (j < 2 and v == 0):
                invalid[j] += 1
                v = math.nan
        values.append(v)
    return values


def _series(symbol, archives, days):
    """Sorted unique UTC labels. Exclude every occurrence of a repeated label."""
    first, stop = _epoch(days[0]), _epoch(days[-1]) + 86400
    entries = []
    unordered = []
    daily = {}
    for day, raw in archives:
        if day not in days or day in daily:
            raise ValueError("unexpected or repeated metrics file")
        items = list(_records(raw, symbol, day))
        stamps = [it[0] for it in items]
        if stamps != sorted(stamps):
            unordered.append(day)
        daily[day] = {"rows": len(stamps), "first": min(stamps), "last": max(stamps)}
        entries.extend(items)
    entries.sort(key=itemgetter(0))
    result = np.empty((len(entries), 7), dtype="<f8")
    missing, invalid, zeros = [0] * 6, [0] * 6, [0] * 6
    duplicates = []
    neighbors = []
    n = outside = excluded = 0
    previous = None
    for stamp, group in groupby(entries, key=itemgetter(0)):
        records = list(group)
        if len(records) > 1:
            # Compare original decimal strings, before rounding to float64.
            duplicates.append(
                {
                    "utc": stamp,
                    "days": [r[1] for r in records],
                    "conflict": len({r[2] for r in records}) > 1,
                }
            )
            excluded += len(records)
            continue
        if not first <= stamp < stop:
            outside += 1
            continue
        payload = records[0][2]
        result[n] = [stamp, *_values(payload, missing, invalid, zeros)]
        if n and result[n - 1, 0] + 300 == stamp and previous == payload:
            neighbors.append(stamp)
        previous = payload
        n += 1
    if not n:
        raise ValueError(f"no usable time labels for {symbol}")
    data = result[:n]
    stamps = data[:, 0].astype(np.int64)
    offset = stamps % 300 != 0
    aligned = stamps[~offset]
    left = np.r_[first, aligned + 300]
    right = np.r_[aligned, stop]
    gaps = left < right
    report = {
        "raw_rows": len(entries),
        "rows": n,
        "outside_window": outside,
        "first": int(stamps[0]),
        "last": int(stamps[-1]),
        "unordered_days": unordered,
        "days": daily,
        "absent_days": sorted(set(days) - set(daily)),
        "off_grid_seconds": stamps[offset].tolist(),
        "missing_grid_slots": (stop - first) // 300 - len(aligned),
        "grid_gaps": np.column_stack((left[gaps], right[gaps])).tolist(),
        "excluded_duplicate_rows": excluded,
        "duplicates": duplicates,
        "identical_neighbors": neighbors,
        "missing": dict(zip(FIELDS, missing, strict=True)),
        "invalid": dict(zip(FIELDS, invalid, strict=True)),
        "zeros": dict(zip(FIELDS, zeros, strict=True)),
        "incomplete_rows": int(np.isnan(data[:, 1:]).any(axis=1).sum()),
    }
    return data, report


def _chunk_path(root, symbol):
    if symbol not in SYMBOLS:
        raise ValueError("expected BTCUSDT or ETHUSDT")
    return launch._safe(root / f"{symbol}.f64.zlib")


def _unpack(blob, n, days):
    if type(n) is not int or not 1 <= n <= 576 * len(days):
        raise ValueError("invalid metric row count")
    size = n * 7 * 8
    obj = zlib.decompressobj()
    try:
        raw = obj.decompress(blob, size + 1)
    except zlib.error as exc:
        raise ValueError("invalid metric chunk") from exc
    if len(raw) != size or not obj.eof or obj.unused_data or obj.unconsumed_tail:
        raise ValueError("truncated or oversized metric chunk")
    return raw


def _tables(root, targets, pins):
    for target in targets:
        s, d, _, _ = target
        yield d, _archive(root, target, pin=pins[_name(s, d)])[2]


def verify(root: Path, *, extra=False):
    """Recheck all raw bytes offline and materialize bounded float64 arrays."""
    root = public._base(root)
    days = TAIL if extra else DAYS
    targets, catalog_sha, absent = _inventory(root, extra=extra)
    pins, download_sha = _download(root, targets, catalog_sha)
    symbols = {}
    pending = {}
    for symbol in SYMBOLS:
        selected = [t for t in targets if t[0] == symbol]
        expected = {
            _name(s, d) + ext for s, d, _, _ in selected for ext in ("", ".CHECKSUM")
        }
        if {p.name for p in (root / symbol).iterdir()} != expected:
            raise ValueError(f"unexpected files for {symbol}")
        matrix, info = _series(symbol, _tables(root, selected, pins), days)
        if info["absent_days"] != absent[symbol]:
            raise ValueError(f"catalog disagrees with data for {symbol}")
        raw = matrix.tobytes(order="C")
        path = _chunk_path(root, symbol)
        if path.exists():
            blob = spot._read(path, len(raw) + 100_000)
            if _unpack(blob, len(matrix), days) != raw:
                raise ValueError(f"changed metric chunk {symbol}")
        else:
            blob = zlib.compress(raw)
            pending[path] = blob
        info.update(chunk_sha256=launch._digest(blob), raw_sha256=launch._digest(raw))
        symbols[symbol] = info
    report = {
        "ok": True,
        "first_day": days[0],
        "last_day": days[-1],
        "archives": len(targets),
        "fields": ["create_time", *FIELDS],
        "timestamp_unit": "UTC Unix seconds",
        "format": "zlib <f8 row-major",
        "checksum_suffix": ".CHECKSUM",
        "catalog_sha256": catalog_sha,
        "download_sha256": download_sha,
        "time_policy": "Unshifted source labels, publication time unknown. Grid gaps are half-open UTC seconds.",
        "issue": "https://github.com/binance/binance-public-data/issues/491",
        "value_policy": "Drop all duplicate labels, preserve original units. Missing, nonfinite, negative and zero OI values become NaN. Count zeros before masking.",
        "symbols": symbols,
    }
    path = launch._safe(root / "verification.json")
    if path.exists():
        public._pin(path, report, None)
        if pending:
            raise ValueError("missing verified metric chunk")
    else:
        job = _Job(root, extra=extra)
        pending[path] = public._pack(report)
        job.check(sum(_blocks(len(value)) for value in pending.values()))
        for dest, data in pending.items():
            job.save(dest, data)
    return report


def _load(root, symbol, days):
    root = public._base(root)
    path = _chunk_path(root, symbol)
    report = launch._read_json(launch._safe(root / "verification.json"))
    if (
        report["ok"] is not True
        or report["first_day"] != days[0]
        or report["last_day"] != days[-1]
        or report["fields"] != ["create_time", *FIELDS]
        or set(report["symbols"]) != set(SYMBOLS)
        or report["catalog_sha256"]
        != launch._digest(spot._read(root / "catalogs.json", 4_000_000))
        or report["download_sha256"]
        != launch._digest(spot._read(root / "download.json", 4_000_000))
    ):
        raise ValueError("wrong metrics capture or changed metadata")
    info = report["symbols"][symbol]
    blob = spot._read(path, 576 * len(days) * 7 * 8 + 100_000)
    if launch._digest(blob) != info["chunk_sha256"]:
        raise ValueError("changed metric chunk")
    raw = _unpack(blob, info["rows"], days)
    if launch._digest(raw) != info["raw_sha256"]:
        raise ValueError("changed metric data")
    a = np.frombuffer(raw, dtype="<f8").reshape(-1, 7).astype(np.float64, copy=True)
    t = a[:, 0]
    missing = [info["missing"][k] + info["invalid"][k] for k in FIELDS]
    if (
        not np.isfinite(t).all()
        or np.any(t != np.floor(t))
        or np.any(np.diff(t) <= 0)
        or t[0] < _epoch(days[0])
        or t[-1] >= _epoch(days[-1]) + 86400
        or t[0] != info["first"]
        or t[-1] != info["last"]
        or np.isinf(a).any()
        or np.any(a[:, 1:] < 0)
        or np.any(a[:, 1:3] == 0)
        or not np.array_equal(np.isnan(a[:, 1:]).sum(axis=0), missing)
        or info["rows"] + info["outside_window"] + info["excluded_duplicate_rows"]
        != info["raw_rows"]
        or int(np.isnan(a[:, 1:]).any(axis=1).sum()) != info["incomplete_rows"]
    ):
        raise ValueError("invalid metrics matrix")
    return a


def load(root: Path, symbol: str) -> np.ndarray:
    """Load the verified main window through December 21, retaining sparse UTC labels."""
    return _load(root, symbol, DAYS)


def load_extra(folder: Path, symbol: str) -> np.ndarray:
    """Load only the separately verified 2026-12-22..26 capture."""
    return _load(folder, symbol, TAIL)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command", choices=["fetch", "verify", "fetch-extra", "verify-extra"]
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=Path)
    args = parser.parse_args(argv)
    try:
        extra = args.command.endswith("-extra")
        if args.seed is not None and args.command != "fetch-extra":
            raise ValueError("--seed only applies to fetch-extra")
        if args.command.startswith("fetch"):
            result = fetch(args.root, args.workers, extra=extra, seed=args.seed)
        else:
            report = verify(args.root, extra=extra)
            result = {
                "ok": report["ok"],
                "archives": report["archives"],
                "symbols": {
                    s: {
                        k: v
                        for k, v in stats.items()
                        if k
                        not in {
                            "days",
                            "unordered_days",
                            "identical_neighbors",
                            "grid_gaps",
                        }
                    }
                    for s, stats in report["symbols"].items()
                },
            }
    except (*launch.ERRORS, KeyError, TypeError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

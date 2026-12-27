"""Public Binance spot 5m extension for 2026-12-01 through 2026-12-21 UTC.

python research_launch_daily.py fetch RAW DAILY --workers 8
python research_launch_daily.py verify RAW DAILY
python research_launch_daily.py fetch-extra RAW DAILY --workers 8
python research_launch_daily.py verify-extra RAW DAILY

Only the two fetch commands use HTTPS. Extra symbols use the original
catalogs and their own files under DAILY/supplement. Verify each capture
before loading its matrix. SHA-256 pins identify the bytes captured locally.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as XML
from zipfile import ZipFile

import numpy as np

import research_crossspot_data as spot
import research_launch_data as launch

PREFIX = "data/spot/daily/klines/"
DAYS = tuple(f"2026-12-{i:02}" for i in range(1, 22))
INDEX_SHA = "c2b47ddbb64789f1a9f86141e7fa8aeca707d1f790efab536edc3bb78321597c"
MAX_BYTES = 240_000_000
RESERVE = 800_000_000
MAX_ZIP = 150_000
MAX_CSV = 200_000
MAX_XML = 500_000
BARS = len(DAYS) * 288


def _names(names):
    if (
        not names
        or not all(isinstance(s, str) for s in names)
        or len({s.casefold() for s in names}) != len(names)
    ):
        raise ValueError("empty or ambiguous spot universe")
    for symbol in names:
        spot._name(symbol, spot.MONTHS[0])
        if len(symbol) > 64:
            raise ValueError("oversized symbol")


def _fixed(raw: Path):
    names, sha = spot._verified_index(launch._safe(raw))
    if len(names) != 794 or sha != INDEX_SHA:
        raise ValueError("changed historical spot universe")
    return tuple(sorted(names))


def _base(folder: Path):
    if folder.drive.startswith("\\\\"):
        raise ValueError("expected a local directory")
    for p in (*folder.absolute().parents, folder.absolute()):
        launch._safe(p)
    return folder.resolve()


def _space(root, size, extra=0):
    if (
        size + extra > MAX_BYTES
        or shutil.disk_usage(root).free < RESERVE + extra + 1_000_000
    ):
        raise spot.AccessStopped("daily capture size or disk limit")


def _size(root):
    return sum(p.stat().st_size for p in root.rglob("*") if launch._safe(p).is_file())


def _store(root, size, path, data):
    _space(root, size, len(data))
    part = launch._safe(path.with_suffix(path.suffix + ".part"))
    if launch._safe(path).exists() or part.exists():
        raise ValueError(f"refusing to overwrite {path.name}")
    with part.open("xb") as stream:
        stream.write(data)
    part.replace(path)


class _Job(launch._Fetch):
    """Reuse the single global 55ms request gate and the fixed S3 client."""

    def __init__(self, root):
        super().__init__(root)
        self.size = _size(root)
        _space(root, self.size)

    def save(self, path, data):
        with self.write:
            _store(self.root, self.size, path, data)
            self.size += len(data)


def _obtain(path: Path, url: str, limit: int, job):
    if launch._safe(path).exists() or job is None:
        return True, spot._read(path, limit)
    return False, job.request(launch.BUCKET + url, limit)


def _pack(doc):
    return json.dumps(
        doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()


def _pin(path: Path, doc, job):
    data = _pack(doc)
    if launch._safe(path).exists() or job is None:
        if spot._read(path, 4_000_000) != data:
            raise ValueError(f"changed {path.name}")
    else:
        job.save(path, data)
    return launch._digest(data)


def _xml(data: bytes, prefix: str, marker: str, *, index=False):
    root = XML.fromstring(data)
    expected = {"Name": "data.binance.vision", "Prefix": prefix, "Marker": marker}
    if index:
        expected["Delimiter"] = "/"
    if root.tag.split("}")[-1] != "ListBucketResult":
        raise ValueError("wrong S3 response")
    for key, value in expected.items():
        if len(root.findall("{*}" + key)) != 1 or root.findtext("{*}" + key) != value:
            raise ValueError(f"invalid S3 {key}")
    flag = root.findtext("{*}IsTruncated")
    if (
        flag not in ("true", "false")
        or len(root.findall("{*}IsTruncated")) != 1
        or any(len(root.findall("{*}" + k)) > 1 for k in ("NextMarker", "MaxKeys"))
        or (index and root.findall("{*}Contents"))
        or (
            not index
            and (
                flag != "false"
                or root.findall("{*}Delimiter")
                or root.findall("{*}CommonPrefixes")
            )
        )
    ):
        raise ValueError("incomplete S3 listing")
    entries = root.findall("{*}CommonPrefixes" if index else "{*}Contents")
    limit = int(root.findtext("{*}MaxKeys", "1000"))
    next_marker = root.findtext("{*}NextMarker") or ""
    if (
        not 0 < limit <= 1000
        or len(entries) > limit
        or flag == "true"
        and (not next_marker or len(entries) != limit)
        or flag == "false"
        and next_marker
    ):
        raise ValueError("invalid S3 pagination")
    return entries, next_marker


def _page(data, marker):
    entries, nxt = _xml(data, PREFIX, marker, index=True)
    prefixes = []
    for entry in entries:
        key = entry.findtext("{*}Prefix") or ""
        if (
            len(entry.findall("{*}Prefix")) != 1
            or not key.startswith(PREFIX)
            or not key.endswith("/")
            or not key[len(PREFIX) : -1].isalnum()
        ):
            raise ValueError("foreign daily prefix")
        prefixes.append(key)
    if (
        not prefixes
        or prefixes != sorted(set(prefixes))
        or prefixes[0] <= marker
        or nxt
        and nxt != prefixes[-1]
    ):
        raise ValueError("invalid daily index order")
    return [s[len(PREFIX) : -1] for s in prefixes if s.endswith("USDT/")], nxt


def _index(folder, job):
    marker = ""
    pages = []
    symbols = []
    while True:
        if len(pages) >= 20:
            raise ValueError("oversized daily index")
        path = folder / f"page-{len(pages):03}.xml"
        suffix = "&marker=" + quote(marker) if marker else ""
        cached, raw = _obtain(
            path, "?delimiter=/&prefix=" + PREFIX + suffix, MAX_XML, job
        )
        names, marker = _page(raw, marker)
        if not cached:
            job.save(path, raw)
        pages.append(launch._digest(raw))
        symbols.extend(names)
        if not marker:
            break
    _names(symbols)
    if {p.name for p in folder.glob("page-*.xml")} != {
        f"page-{i:03}.xml" for i in range(len(pages))
    }:
        raise ValueError("unexpected daily index pages")
    return symbols, pages


def _prefix(symbol):
    return PREFIX + symbol + "/5m/"


def _listing(folder, symbol, job, *, dates=DAYS):
    prefix = _prefix(symbol)
    marker = prefix + symbol + "-5m-2026-12-"
    path = folder / "catalogs" / f"{symbol}.xml"
    url = "?prefix=" + quote(prefix) + "&marker=" + quote(marker)
    cached, data = _obtain(path, url, MAX_XML, job)
    entries, _ = _xml(data, prefix, marker)
    files = {}
    previous = marker
    pattern = re.compile(
        re.escape(prefix + symbol) + r"-5m-(\d{4}-\d\d-\d\d)\.zip(\.CHECKSUM)?"
    )
    for entry in entries:
        key = entry.findtext("{*}Key") or ""
        m = pattern.fullmatch(key)
        if (
            not m
            or key <= previous
            or len(entry.findall("{*}Key")) != 1
            or len(entry.findall("{*}Size")) != 1
        ):
            raise ValueError(f"invalid daily key for {symbol}")
        previous = key
        day = date.fromisoformat(m[1]).isoformat()
        size = int(entry.findtext("{*}Size") or "0")
        if not 0 < size <= (512 if m[2] else MAX_ZIP):
            raise ValueError(f"invalid daily size {symbol} {day}")
        if day in dates:
            files[(day, bool(m[2]))] = size
    days = sorted({day for day, _ in files})
    if len(files) != 2 * len(days):
        raise ValueError(f"unpaired daily ZIP for {symbol}")
    pairs = [(symbol, d, files[d, False], files[d, True]) for d in days]
    if not cached:
        job.save(path, data)
    return cached, (launch._digest(data), pairs)


def _inventory(folder, names, job=None, pool=None):
    symbols, pages = _index(folder, job)
    universe = sorted(set(names).union(symbols))
    _names(universe)
    catalogs = launch._safe(folder / "catalogs")
    if job is not None:
        catalogs.mkdir(exist_ok=True)
        inventory = job.run(
            pool, "listings", universe, lambda s: _listing(folder, s, job)
        )
    else:
        inventory = {s: _listing(folder, s, None)[1] for s in universe}
    if {p.name for p in catalogs.iterdir()} != {s + ".xml" for s in universe}:
        raise ValueError("incomplete daily catalogs")
    fixed_only = sorted(set(names) - set(symbols))
    daily_only = sorted(set(symbols) - set(names))
    if any(inventory[s][1] for s in fixed_only):
        raise ValueError("daily pages disagree with individual listings")
    summary = {
        "daily_only": daily_only,
        "fixed_only": fixed_only,
        "symbols_indexed": len(symbols),
        "fixed_symbols": sorted(names),
        "daily_only_dates": {s: [r[1] for r in inventory[s][1]] for s in daily_only},
    }
    doc = {
        **summary,
        "pages": pages,
        "catalogs": {s: v[0] for s, v in inventory.items()},
    }
    summary["catalog_sha256"] = _pin(folder / "catalogs.json", doc, job)
    targets = [r for s in sorted(names) for r in inventory[s][1]]
    if not targets:
        raise ValueError("no December archives in daily inventory")
    extra = [r for s in daily_only for r in inventory[s][1]]
    return targets, summary, extra


def _filename(symbol, day):
    return f"{symbol}-5m-{day}.zip"


def _archive(folder, target, job=None, pin=None):
    symbol, day, zsize, csize = target
    name = _filename(symbol, day)
    url = "/" + quote(_prefix(symbol) + name)
    checksum = folder / day / (name + ".CHECKSUM")
    path = folder / day / name
    c, manifest = _obtain(checksum, url + ".CHECKSUM", csize, job)
    sha = spot._digest(name, manifest)
    if len(manifest) != csize or pin is not None and pin != sha:
        raise ValueError(f"changed daily checksum {name}")
    z, data = _obtain(path, url, zsize, job)
    if len(data) != zsize or launch._digest(data) != sha:
        raise ValueError(f"changed daily ZIP size or SHA-256 {name}")
    # The shared reader allows full monthly archives. Bound this daily member
    # before it can be decompressed, then reuse the hash, member and CRC checks.
    with ZipFile(BytesIO(data)) as archive:
        if any(info.file_size > MAX_CSV for info in archive.infolist()):
            raise ValueError(f"oversized daily CSV {name}")
    raw = spot.checked_csv(name, data, manifest)
    if job is not None:
        if not c:
            job.save(checksum, manifest)
        if not z:
            job.save(path, data)
    return c and z, sha, raw


def _fetch_files(job, pool, folder, targets, summary, *, dates=DAYS):
    sizes = sum(z + c for _, _, z, c in targets)
    print(
        "index",
        summary["symbols_indexed"],
        "daily only",
        len(summary["daily_only"]),
        "fixed only",
        len(summary["fixed_only"]),
        "pairs",
        len(targets),
        "bytes",
        sizes,
        flush=True,
    )
    if sizes > MAX_BYTES or len(targets) != len({(s, d) for s, d, _, _ in targets}):
        raise spot.AccessStopped("oversized or repeated daily inventory")
    for day in dates:
        launch._safe(folder / day).mkdir(exist_ok=True)
    pins = {}
    missing = sum(
        size
        for s, d, z, c in targets
        for suffix, size in (("", z), (".CHECKSUM", c))
        if not (folder / d / (_filename(s, d) + suffix)).exists()
    )
    if launch._safe(folder / "download.json").exists():
        pins, _ = _download(folder, targets, summary)
    else:
        pending = {_filename(s, d): "0" * 64 for s, d, _, _ in targets}
        missing += len(_pack({**summary, "files": pending}))
    _space(job.root, job.size, missing)

    def load_file(target):
        symbol, day, _, _ = target
        pin = pins.get(_filename(symbol, day))
        return _archive(folder, target, job, pin)[:2]

    done = job.run(pool, "archives", targets, load_file)
    report = {
        **summary,
        "files": {_filename(s, d): sha for (s, d, _, _), sha in done.items()},
    }
    _pin(folder / "download.json", report, job)
    return {"archives": len(done), "stored_bytes": job.size}


def fetch(folder: Path, names: tuple[str, ...], workers: int = 8):
    _names(names)
    if not 1 <= workers <= 8:
        raise ValueError("use 1 to 8 workers")
    folder = _base(folder)
    folder.mkdir(parents=True, exist_ok=True)
    job = _Job(folder)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        targets, summary, _ = _inventory(folder, names, job, pool)
        return _fetch_files(job, pool, folder, targets, summary)


def _download(folder, targets, summary):
    path = folder / "download.json"
    pins = launch._read_json(path)["files"]
    if (
        not isinstance(pins, dict)
        or set(pins) != {_filename(s, d) for s, d, _, _ in targets}
        or not all(re.fullmatch("[0-9a-f]{64}", v) for v in pins.values())
    ):
        raise ValueError("missing or invalid daily hash pin")
    return pins, _pin(path, {**summary, "files": pins}, None)


def _selection(root, names, extra):
    _names(names)
    targets, summary, additional = _inventory(root, names)
    if not extra:
        return root, targets, summary, names
    _, primary_sha = _download(root, targets, summary)
    if not additional:
        raise ValueError("no additional symbols available")
    summary = {**summary, "primary_download_sha256": primary_sha}
    return (
        launch._safe(root / "supplement"),
        additional,
        summary,
        tuple(summary["daily_only"]),
    )


def fetch_supplement(folder: Path, names: tuple[str, ...], workers: int = 8):
    """Fetch only additional dates already listed in the original capture."""
    if not 1 <= workers <= 8:
        raise ValueError("use 1 to 8 workers")
    root = _base(folder)
    dest, targets, summary, _ = _selection(root, names, True)
    job = _Job(root)
    dest.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return _fetch_files(job, pool, dest, targets, summary)


def _decode(folder, targets, pins, *, calendar=DAYS):
    # Validate each ZIP separately, then parse consecutive files in one pass.
    # Strict ordering plus identical per-day counts keeps every row in the
    # correct file and checks the close before a gap even across UTC midnight.
    parts = []
    counts = np.zeros(len(calendar), dtype=np.int32)
    for target in targets:
        symbol, day, _, _ = target
        name = _filename(symbol, day)
        _, _, data = _archive(folder, target, pin=pins[name])
        if not data.endswith(b"\n"):
            data += b"\n"
        n = data.count(b"\n")
        if not 0 < n <= 288:
            raise ValueError(f"invalid daily row count {name}")
        counts[calendar.index(day)] = n
        parts.append(data)
    terminal = []
    try:
        idx, x = launch._parse(b"".join(parts), "2026-12", terminal=terminal)
    except ValueError as exc:
        raise ValueError(f"invalid December data {targets[0][0]}: {exc}") from exc
    if not np.array_equal(np.bincount(idx // 288, minlength=len(calendar)), counts):
        raise ValueError(f"wrong UTC day for {targets[0][0]}")
    return idx, x, terminal


def _audit(root, names, extra, materialize):
    folder, targets, summary, universe = _selection(root, names, extra)
    pins, download_sha = _download(folder, targets, summary)
    by_symbol = defaultdict(list)
    expected = defaultdict(set)
    for target in targets:
        symbol, day, _, _ = target
        by_symbol[symbol].append(target)
        name = _filename(symbol, day)
        expected[day].update((name, name + ".CHECKSUM"))
    for day in DAYS:
        if {p.name for p in launch._safe(folder / day).iterdir()} != expected[day]:
            raise ValueError(f"unexpected daily archive inventory on {day}")
    active = tuple(s for s in universe if s in by_symbol)
    matrix = np.full(
        (BARS, len(active) if materialize else 0, len(spot.FIELDS)), np.nan
    )
    observed = np.zeros(BARS, dtype=np.int32)
    zero = np.zeros_like(observed)
    files = {}
    for col, symbol in enumerate(active):
        idx, x, terminal = _decode(folder, by_symbol[symbol], pins)
        if materialize:
            matrix[idx, col] = x
        idle = x[:, 4] == 0
        observed[idx] += 1
        zero[idx[idle]] += 1
        left = np.r_[0, idx + 1]
        right = np.r_[idx, BARS]
        gaps = left < right
        files[symbol] = {
            "rows": len(idx),
            "zero_volume_rows": int(idle.sum()),
            "archives": len(by_symbol[symbol]),
            "terminal_ms_close": terminal,
            "gaps": np.column_stack((left[gaps], right[gaps])).tolist(),
        }
    counts = Counter(day for _, day, _, _ in targets)
    days = {}
    for i, day in enumerate(DAYS):
        slots = slice(i * 288, (i + 1) * 288)
        n = int(observed[slots].sum())
        days[day] = {
            "archives": counts[day],
            "rows": n,
            "zero_volume_rows": int(zero[slots].sum()),
            "gap_rows": counts[day] * 288 - n,
            "missing_rows": len(universe) * 288 - n,
        }
    start = launch._calendar("2026-12")[0] * 1000
    rows = int(observed.sum())
    report = {
        "ok": True,
        "scope": "supplement" if extra else "fixed",
        "start_ms": start,
        "stop_ms": start + BARS * 300_000,
        "interval_seconds": 300,
        "bars": BARS,
        "fields": list(spot.FIELDS),
        "source_timestamp_unit": "us",
        "catalog_sha256": summary["catalog_sha256"],
        "download_sha256": download_sha,
        "symbols_indexed": summary["symbols_indexed"],
        "fixed_only": summary["fixed_only"],
        "daily_only_dates": summary["daily_only_dates"],
        "symbols_eligible": len(universe),
        "symbols_available": len(active),
        "symbols": sorted(active),
        "absent": sorted(set(universe) - set(active)),
        "archives": len(targets),
        "rows": rows,
        "zero_volume_rows": int(zero.sum()),
        "absent_rows": (len(universe) - len(active)) * BARS,
        "gap_rows": len(active) * BARS - rows,
        "missing_rows": len(universe) * BARS - rows,
        "gaps_inside_archives": len(targets) * 288 - rows,
        "terminal_rows": sum(len(f["terminal_ms_close"]) for f in files.values()),
        "files": files,
        "days": days,
        "coverage": {
            "observed": observed.tolist(),
            "zero_volume": zero.tolist(),
            "missing": (len(universe) - observed).tolist(),
        },
    }
    path = launch._safe(folder / "verification.json")
    if materialize or path.exists():
        _pin(path, report, None)
    else:
        _store(root, _size(root), path, _pack(report))
    return report, active, matrix


def verify(folder: Path, names: tuple[str, ...], *, extra: bool = False):
    """Offline verification. Gap endpoints are half-open UTC 5m month indices."""
    return _audit(_base(folder), names, extra, False)[0]


def december(
    folder: Path, names: tuple[str, ...]
) -> tuple[tuple[str, ...], np.ndarray]:
    """Recheck the fixed capture and return sparse candles in input name order."""
    _, active, data = _audit(_base(folder), names, False, True)
    return active, data


def supplement(folder: Path) -> tuple[tuple[str, ...], np.ndarray]:
    """Recheck only additional symbols. The original archive stays unchanged."""
    root = _base(folder)
    names = tuple(launch._read_json(root / "catalogs.json")["fixed_symbols"])
    _, active, data = _audit(root, names, True, True)
    return active, data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command", choices=["fetch", "verify", "fetch-extra", "verify-extra"]
    )
    parser.add_argument("raw", type=Path)
    parser.add_argument("daily", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        raw, folder = _base(args.raw), _base(args.daily)
        if raw.is_relative_to(folder) or folder.is_relative_to(raw):
            raise ValueError("RAW and DAILY must be separate")
        names = _fixed(raw)
        if args.command in ("fetch", "fetch-extra"):
            run = fetch_supplement if args.command == "fetch-extra" else fetch
            result = run(folder, names, args.workers)
        else:
            report = verify(folder, names, extra=args.command == "verify-extra")
            result = {
                k: v
                for k, v in report.items()
                if k
                not in {
                    "coverage",
                    "files",
                    "days",
                    "symbols",
                    "absent",
                    "daily_only_dates",
                }
            }
    except (*launch.ERRORS, KeyError, TypeError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

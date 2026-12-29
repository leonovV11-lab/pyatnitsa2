"""Pinned public 5m spot ZIPs from independent historical samples.

python research_launch_holdout_data.py plan ROOT
python research_launch_holdout_data.py collect ROOT --workers 4
python research_launch_holdout_data.py verify ROOT
python research_launch_holdout_data.py plan ROOT --series H
python research_launch_holdout_data.py collect ROOT --series H --workers 3
python research_launch_holdout_data.py verify ROOT --series H

ROOT contains the original raw/ catalogs. The default G covers November
2023 to May 2024 in holdout13/. H covers July 2022 to March 2023 in
holdout16/. Only collect can use HTTPS and write files. Preserve each
series' transfer.json on restart for its own cumulative response-body cap.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from urllib.parse import quote

import numpy as np

import research_crossspot_data as spot
import research_launch_daily as daily
import research_launch_data as raw
from research_launch_prior import CATALOG, Job, Target

MONTHS = ("2023-11", "2023-12", "2024-01", "2024-02", "2024-03", "2024-04", "2024-05")
SYMBOLS = 794
ARCHIVES = 2649
SOURCE_BYTES = 870_373_706
H_MONTHS = (
    "2022-07",
    "2022-08",
    "2022-09",
    "2022-10",
    "2022-11",
    "2022-12",
    "2023-01",
    "2023-02",
    "2023-03",
)
H_ARCHIVES = 3089
H_ZIP_BYTES = 904_344_531
H_SOURCE_BYTES = 904_618_398
NETWORK = 1_000_000_000
INTERVAL = 0.080

# Only these original CSV bytes have been checked for a partial interval.
# Entries are zero-based CSV row, UTC open ms and inclusive UTC close ms.
_PARTIALS = {
    ("AEURUSDT", "2023-12"): (
        "8f32c09ba6a02db68168e2c78b79ce5b1924ce73578948f566c83769138533db",
        ((7, 1701686100000, 1701686159999), (368, 1701801000000, 1701801119999)),
    )
}


def _layout(root: Path, series: str = "G"):
    if series == "G":
        folder, months, count_expected, bytes_expected = (
            "holdout13",
            MONTHS,
            ARCHIVES,
            SOURCE_BYTES,
        )
    elif series == "H":
        folder, months, count_expected, bytes_expected = (
            "holdout16",
            H_MONTHS,
            H_ARCHIVES,
            H_SOURCE_BYTES,
        )
    else:
        raise ValueError("expected series G or H")
    root = daily._base(root)
    inventory, digest = raw._inventory(root / "raw")
    if digest != CATALOG or len(inventory) != SYMBOLS:
        raise ValueError("expected original public spot catalogs")
    universe = tuple(sorted(inventory))
    dates: dict[str, list[Target]] = {}
    for month in months:
        targets = []
        for symbol in universe:
            files = inventory[symbol][1]
            name = f"{symbol}-5m-{month}.zip"
            check = name + ".CHECKSUM"
            if (name in files) != (check in files):
                raise ValueError("unpaired archive " + name)
            if name in files:
                targets.append(Target(symbol, month, files[name], files[check]))
        dates[month] = targets
    size = sum(t.size for targets in dates.values() for t in targets)
    count = sum(map(len, dates.values()))
    if count != count_expected or size != bytes_expected or size > NETWORK:
        raise ValueError(f"unexpected {series} archive count or size")
    if (
        series == "H"
        and sum(t.packed for ts in dates.values() for t in ts) != H_ZIP_BYTES
    ):
        raise ValueError("unexpected H ZIP total")
    return raw._safe(root / folder), universe, dates


def plan(root: Path, *, series: str = "G") -> dict:
    """Validate the original listings without reading prices or creating files."""
    _, universe, dates = _layout(root, series)
    return {
        "catalog_sha256": CATALOG,
        "symbols_indexed": len(universe),
        "archives": sum(map(len, dates.values())),
        "source_bytes": sum(t.size for ts in dates.values() for t in ts),
        **({"series": "H", "zip_bytes": H_ZIP_BYTES} if series == "H" else {}),
        "months": {
            m: {"archives": len(ts), "source_bytes": sum(t.size for t in ts)}
            for m, ts in dates.items()
        },
    }


def names(root: Path, *, series: str = "G") -> tuple[str, ...]:
    """Frozen global ticker order, including inactive tickers."""
    return _layout(root, series)[1]


def _file(path: Path) -> Path:
    raw._safe(path)
    if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("unexpected file or hardlink: " + path.name)
    return path


def _save(path: Path, data: bytes):
    _file(path)
    _file(path.with_suffix(path.suffix + ".part"))
    raw._save(path, data)


def _seal(path: Path, doc: dict, write: bool) -> str:
    """Create once, then require the identical canonical bytes, even on resume."""
    payload = daily._pack(doc)
    if len(payload) > 4_000_000:
        raise ValueError("oversized metadata")
    if write and not _file(path).exists():
        _save(path, payload)
    if spot._read(_file(path), 4_000_000) != payload:
        raise ValueError(f"changed {path.name}")
    return raw._digest(payload)


@contextmanager
def _exclusive(dest: Path):
    # An OS lock is released on process termination, including a lost console.
    with _file(dest / "collect.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class _Job(Job):
    """Use the same TLS client and retry gate as the earlier spot capture."""

    def __init__(self, dest: Path):
        super().__init__(dest)
        self.ledger = _file(dest / "transfer.json")
        if self.ledger.exists():
            doc = raw._read_json(self.ledger)
            if (
                doc.get("catalog_sha256") != CATALOG
                or type(doc.get("attempts")) is not int
                or type(doc.get("charged_bytes")) is not int
                or not 0 <= doc["attempts"] * 4096 <= doc["charged_bytes"] <= NETWORK
            ):
                raise ValueError("invalid cumulative transfer record")
            self.attempts = doc["attempts"]
            self.charged = doc["charged_bytes"]

    def save(self, path, data):
        with self.write:
            _save(path, data)

    def permit(self, maximum):
        # Invoked before every HTTP request including automatic retries.
        # PublicFiles reads limit+1 for a 200 and up to 4096 for a 404.
        with self.pace:
            charge = max(maximum + 1, 4096)
            if self.client.stop.is_set() or self.charged + charge > NETWORK:
                self.client.stop.set()
                raise raw.AccessStopped("capture stopped or byte ceiling reached")
            raw._space(self.root, maximum)
            self.attempts += 1
            self.charged += charge
            self.save(
                self.ledger,
                daily._pack(
                    {
                        "catalog_sha256": CATALOG,
                        "attempts": self.attempts,
                        "charged_bytes": self.charged,
                    }
                ),
            )
            time.sleep(max(0.0, self.last + INTERVAL - time.monotonic()))
            if self.client.stop.is_set():
                raise raw.AccessStopped("capture stopped")
            self.last = time.monotonic()


def _inventory(dest: Path, dates, *, complete: bool):
    """Check the dedicated subtree, including cached objects before a restart."""
    folder = raw._safe(dest / "raw")
    months = {p.name for p in folder.iterdir()} if folder.exists() else set()
    if not months.issubset(dates) or (complete and months != set(dates)):
        raise ValueError("missing or foreign month in archive inventory")
    cached = 0
    for month in months:
        directory = raw._safe(folder / month)
        expected = {t.name: t.packed for t in dates[month]}
        expected.update({t.name + ".CHECKSUM": t.checksum for t in dates[month]})
        entries = {_file(p).name for p in directory.iterdir()}
        allowed = set(expected) | {"download.json"}
        if complete and entries != allowed:
            raise ValueError("incomplete archive: " + month)
        for name in entries:
            path = directory / name
            if name in expected:
                if path.stat().st_size != expected[name]:
                    raise ValueError("unexpected object length: " + name)
                cached += expected[name]
            elif name not in allowed and (
                not name.endswith(".part")
                or name[:-5] not in allowed
                or name[:-5] in entries
            ):
                raise ValueError("foreign file: " + name)
    return cached


def _object(path: Path, url: str, size: int, job: _Job | None):
    if _file(path).exists() or job is None:
        data = spot._read(path, size)
        if len(data) != size:
            raise ValueError("unexpected object length: " + path.name)
        return True, data
    part = _file(path.with_suffix(path.suffix + ".part"))
    if part.exists() and part.stat().st_size == size:
        return False, spot._read(part, size)
    return False, job.request(url, size)


# On 24 March 2023 the 12:35 UTC row is short in 351 archives. The next
# observed open in each is 14:00 UTC. Both the full ZIP manifest and every
# (CSV hash, slot, open, close, following open) tuple were checked separately.
_MARCH_DOWNLOAD_SHA = "97d221507cbef19c00339a8936a433f1da2163cb01c871a96c002f33f6c63975"
_MARCH_CLOCK_SHA = "581eca56eba48f54645237f51e3cb589497632e0f5eafd1c8a46d1e36fdc1b85"


def _march_clocks(rows: list[bytes]):
    opened = 1679661300000
    for i, row in enumerate(rows):
        if not row.startswith(b"1679661300000,"):
            continue
        if not raw.RECORDS[13].fullmatch(row):
            raise ValueError("malformed 24 March row")
        fields = row.split(b",")
        closed = int(fields[6])
        if closed == opened + 299999:
            return ()
        if (
            not 1679661579953 <= closed <= 1679661588553
            or not 0 < i < len(rows) - 1
            or not rows[i - 1].startswith(b"1679661000000,")
            or not rows[i + 1].startswith(b"1679666400000,")
            or len(set(fields[1:5])) != 1
            or any(float(fields[j]) != 0 for j in (5, 7, 8, 9, 10, 11))
        ):
            raise ValueError("unexpected short 24 March row")
        return ((i, opened, closed),)
    return ()


def _check_march(month: str, files):
    if month != "2023-03":
        return
    pins = {}
    for symbol, record in files.items():
        if record.get("excluded_partial"):
            [short] = record["excluded_partial"]
            pins[symbol] = [
                record["csv_sha256"],
                short["slot"],
                short["open_ms"],
                short["close_ms"],
                short["following_open_ms"],
            ]
    if raw._digest(daily._pack(pins)) != _MARCH_CLOCK_SHA:
        raise ValueError("changed March CSVs or partial interval clocks")


def _complete(symbol: str, month: str, data: bytes):
    """Keep the original ZIP intact. Drop only pinned short bars followed by a gap."""
    spec = _PARTIALS.get((symbol, month))
    if month == "2023-03":
        rows = data.splitlines()
        clocks = _march_clocks(rows)
        if not clocks:
            return data, []
    else:
        if spec is None:
            return data, []
        digest, clocks = spec
        if raw._digest(data) != digest:
            raise ValueError("changed partial-bar source: " + symbol)
        rows = data.splitlines()
    start, bars = raw._calendar(month)
    log = []
    for index, opened, closed in clocks:
        current = rows[index].split(b",")
        following = (
            int(rows[index + 1].split(b",", 1)[0]) if index + 1 < len(rows) else None
        )
        slot, offset = divmod(opened - start * 1000, 300_000)
        if (
            len(current) != 12
            or (int(current[0]), int(current[6])) != (opened, closed)
            or offset
            or not 0 <= slot < bars
            or not 0 < closed - opened + 1 < 300_000
            or (index > 0 and int(rows[index - 1].split(b",", 1)[0]) >= opened)
            or (following is not None and following <= opened + 300_000)
        ):
            raise ValueError("unverified partial bar: " + symbol)
        log.append(
            {
                "slot": slot,
                "open_ms": opened,
                "close_ms": closed,
                "duration_ms": closed - opened + 1,
                "following_open_ms": following,
                "reason": "incomplete_5m_before_gap",
            }
        )
    for index, _, _ in reversed(clocks):
        del rows[index]
    return b"\n".join(rows) + b"\n", log


def _decode(folder: Path, target: Target, pin: str | None, job: _Job | None = None):
    name = target.name
    url = raw.BUCKET + "/" + quote(raw._prefix(target.symbol) + name)
    check = folder / (name + ".CHECKSUM")
    c, manifest = _object(check, url + ".CHECKSUM", target.checksum, job)
    sha = spot._digest(name, manifest)
    if pin is not None and pin != sha:
        raise ValueError("changed ZIP pin: " + name)
    if not c and job is not None:
        job.save(check, manifest)
    z, packed = _object(folder / name, url, target.packed, job)
    data = spot.checked_csv(name, packed, manifest)
    if not z and job is not None:
        job.save(folder / name, packed)
    repeated = []
    complete, partial = _complete(target.symbol, target.month, data)
    try:
        slots, values = raw._parse(complete, target.month, duplicates=repeated)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    bars = raw._calendar(target.month)[1]
    left, right = np.r_[0, slots + 1], np.r_[slots, bars]
    gap = left < right
    record = {
        "sha256": sha,
        "checksum_sha256": raw._digest(manifest),
        "rows": len(slots),
        "zero_volume_rows": int(np.count_nonzero(values[:, 4] == 0)),
        "gaps": np.column_stack((left[gap], right[gap])).tolist(),
        "duplicates": repeated,
    }
    if partial:
        record.update(csv_sha256=raw._digest(data), excluded_partial=partial)
    return slots, values, record, c and z


def _pins(folder: Path, month: str, targets: list[Target], expected: str | None = None):
    path = _file(folder / "download.json")
    data = spot._read(path, 4_000_000)
    if expected is not None and raw._digest(data) != expected:
        raise ValueError("changed download manifest: " + month)
    if month == "2023-03" and raw._digest(data) != _MARCH_DOWNLOAD_SHA:
        raise ValueError("changed March ZIPs")
    doc = json.loads(data, object_pairs_hook=spot._object)
    pins = doc.get("files")
    if (
        not isinstance(pins, dict)
        or set(pins) != {t.symbol for t in targets}
        or not all(
            isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)
            for v in pins.values()
        )
        or doc != {"month": month, "catalog_sha256": CATALOG, "files": pins}
    ):
        raise ValueError("invalid ZIP manifest: " + month)
    return pins


def _month(dest: Path, month: str, targets: list[Target], job: _Job | None, pool):
    folder = raw._safe(dest / "raw" / month)
    if job is not None:
        folder.mkdir(exist_ok=True)
    path = _file(folder / "download.json")
    pins = _pins(folder, month, targets) if path.exists() or job is None else {}

    def inspect(t: Target):
        _, _, record, cached = _decode(folder, t, pins.get(t.symbol), job)
        return cached, record

    if job is None:
        files = {t.symbol: inspect(t)[1] for t in targets}
    else:
        with redirect_stdout(sys.stderr):
            records = job.run(pool, month, targets, inspect)
        files = {t.symbol: records[t] for t in targets}
    _check_march(month, files)
    document = {
        "month": month,
        "catalog_sha256": CATALOG,
        "files": {s: r["sha256"] for s, r in files.items()},
    }
    if month == "2023-03" and raw._digest(daily._pack(document)) != _MARCH_DOWNLOAD_SHA:
        raise ValueError("unexpected March ZIP set")
    digest = _seal(path, document, job is not None)
    first, bars = raw._calendar(month)
    rows = sum(r["rows"] for r in files.values())
    return {
        "download_sha256": digest,
        "archives": len(files),
        "source_bytes": sum(t.size for t in targets),
        "start_ms": first * 1000,
        "bars": bars,
        "rows": rows,
        "gap_rows": len(files) * bars - rows,
        "absent_rows": (SYMBOLS - len(files)) * bars,
        "zero_volume_rows": sum(r["zero_volume_rows"] for r in files.values()),
        "repeated_rows": sum(len(r["duplicates"]) for r in files.values()),
        "excluded_partial_rows": sum(
            len(r.get("excluded_partial", [])) for r in files.values()
        ),
        "files": files,
    }


def _run(dest: Path, dates, job: _Job | None = None, pool=None, *, series: str):
    months = {
        month: _month(dest, month, targets, job, pool)
        for month, targets in dates.items()
    }
    if _inventory(dest, dates, complete=True) != sum(
        m["source_bytes"] for m in months.values()
    ):
        raise ValueError(f"{series} source size changed")
    counts = {
        key: sum(m[key] for m in months.values())
        for key in (
            "archives",
            "source_bytes",
            "rows",
            "gap_rows",
            "absent_rows",
            "zero_volume_rows",
            "repeated_rows",
            "excluded_partial_rows",
        )
    }
    summary = {
        "ok": True,
        "catalog_sha256": CATALOG,
        "symbols_indexed": SYMBOLS,
        **({"series": "H", "zip_bytes": H_ZIP_BYTES} if series == "H" else {}),
        **counts,
    }
    report = {
        **summary,
        "fields": list(raw.FIELDS),
        "interval_seconds": 300,
        "source_timestamp_unit": "ms",
        "months": months,
    }
    digest = _seal(dest / "source.json", report, job is not None)
    return {**summary, "source_sha256": digest}


def collect(root: Path, workers: int = 4, *, series: str = "G") -> dict:
    """Only this entry point may create files or use the public HTTPS client."""
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("use 1 to 4 workers")
    dest, _, dates = _layout(root, series)
    raw._space(dest.parent)
    dest.mkdir(exist_ok=True)
    with _exclusive(dest):
        cached = _inventory(dest, dates, complete=(dest / "source.json").exists())
        size = sum(t.size for ts in dates.values() for t in ts)
        raw._space(dest, size - cached + 10_000_000)
        raw._safe(dest / "raw").mkdir(exist_ok=True)
        job = _Job(dest)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result = _run(dest, dates, job, pool, series=series)
        return {**result, "attempts": job.attempts, "charged_bytes": job.charged}


def verify(root: Path, *, series: str = "G") -> dict:
    """Offline replay of every file, clock, row and manifest. Never repair."""
    dest, _, dates = _layout(root, series)
    _inventory(dest, dates, complete=True)
    return _run(dest, dates, series=series)


class Archive:
    """Reuse frozen catalog metadata across months, streaming one symbol at a time."""

    def __init__(
        self, root: Path, *, series: str = "G", source_sha256: str | None = None
    ):
        self.dest, self.names, self._dates = _layout(root, series)
        self.series = series
        self._folder = raw._safe(self.dest / "raw")
        payload = spot._read(_file(self.dest / "source.json"), 4_000_000)
        self.source_sha256 = raw._digest(payload)
        if source_sha256 is not None and source_sha256 != self.source_sha256:
            raise ValueError(f"changed {series} source pin")
        doc = json.loads(payload, object_pairs_hook=spot._object)
        if (
            doc["ok"] is not True
            or doc["catalog_sha256"] != CATALOG
            or doc.get("series", "G") != series
            or (series == "H" and doc.get("zip_bytes") != H_ZIP_BYTES)
            or doc["archives"] != sum(map(len, self._dates.values()))
            or doc["source_bytes"]
            != sum(t.size for ts in self._dates.values() for t in ts)
            or set(doc["months"]) != set(self._dates)
            or doc["fields"] != list(raw.FIELDS)
        ):
            raise ValueError(f"unverified {series} source")
        self._months = doc["months"]
        for month, report in self._months.items():
            _check_march(month, report["files"])

    def items(
        self, month: str, symbols: Iterable[str] | None = None
    ) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        """Yield (symbol, UTC month slots, FIELDS) in names order. Skip absent symbols."""
        if month not in self._dates:
            raise ValueError(f"expected a {self.series} month")
        selected = set(
            self.names
            if symbols is None
            else [symbols]
            if isinstance(symbols, str)
            else symbols
        )
        if not selected.issubset(self.names):
            raise ValueError("symbol outside archive catalog")
        folder = raw._safe(self._folder / month)
        targets = self._dates[month]
        source = self._months[month]
        pins = _pins(folder, month, targets, source["download_sha256"])
        for t in targets:
            if t.symbol in selected:
                slots, values, record, _ = _decode(folder, t, pins[t.symbol])
                if record != source["files"][t.symbol]:
                    raise ValueError("changed archive: " + t.name)
                yield t.symbol, slots, values


def items(
    root: Path, month: str, symbols: Iterable[str] | None = None, *, series: str = "G"
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    return Archive(root, series=series).items(month, symbols)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "collect", "verify"):
        sub = commands.add_parser(name, allow_abbrev=False)
        sub.add_argument("root", type=Path)
        sub.add_argument("--series", choices=("G", "H"), default="G")
        if name == "collect":
            sub.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args(argv)
    if args.action == "collect":
        result = collect(args.root, args.workers, series=args.series)
    else:
        result = (plan if args.action == "plan" else verify)(
            args.root, series=args.series
        )
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

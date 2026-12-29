"""Pinned public 5m spot ZIPs for November 2023 through May 2024.

python research_launch_holdout_data.py plan ROOT
python research_launch_holdout_data.py collect ROOT --workers 4
python research_launch_holdout_data.py verify ROOT

ROOT contains the original raw/ catalogs. Only collect can use HTTPS or
write to holdout13/. Keep transfer.json across restarts for the cumulative
response-body budget. source.json is independent of retries and timing.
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


def _layout(root: Path):
    root = daily._base(root)
    inventory, digest = raw._inventory(root / "raw")
    if digest != CATALOG or len(inventory) != SYMBOLS:
        raise ValueError("expected original public spot catalogs")
    universe = tuple(sorted(inventory))
    dates: dict[str, list[Target]] = {}
    for month in MONTHS:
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
    if count != ARCHIVES or size != SOURCE_BYTES or size > NETWORK:
        raise ValueError("unexpected G archive count or size")
    return raw._safe(root / "holdout13"), universe, dates


def plan(root: Path) -> dict:
    """Validate the original listings without reading prices or creating files."""
    _, universe, dates = _layout(root)
    return {
        "catalog_sha256": CATALOG,
        "symbols_indexed": len(universe),
        "archives": ARCHIVES,
        "source_bytes": SOURCE_BYTES,
        "months": {
            m: {"archives": len(ts), "source_bytes": sum(t.size for t in ts)}
            for m, ts in dates.items()
        },
    }


def names(root: Path) -> tuple[str, ...]:
    """Frozen global ticker order, including inactive tickers."""
    return _layout(root)[1]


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
                raise raw.AccessStopped("G capture stopped or byte ceiling reached")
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
                raise raw.AccessStopped("G capture stopped")
            self.last = time.monotonic()


def _inventory(dest: Path, dates, *, complete: bool):
    """Check the dedicated subtree, including cached objects before a restart."""
    folder = raw._safe(dest / "raw")
    months = {p.name for p in folder.iterdir()} if folder.exists() else set()
    if not months.issubset(dates) or (complete and months != set(dates)):
        raise ValueError("missing or foreign month in G inventory")
    cached = 0
    for month in months:
        directory = raw._safe(folder / month)
        expected = {t.name: t.packed for t in dates[month]}
        expected.update({t.name + ".CHECKSUM": t.checksum for t in dates[month]})
        entries = {_file(p).name for p in directory.iterdir()}
        allowed = set(expected) | {"download.json"}
        if complete and entries != allowed:
            raise ValueError("incomplete G archive: " + month)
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


def _complete(symbol: str, month: str, data: bytes):
    """Keep the original ZIP intact. Drop only pinned short bars followed by a gap."""
    spec = _PARTIALS.get((symbol, month))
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
    digest = _seal(
        path,
        {
            "month": month,
            "catalog_sha256": CATALOG,
            "files": {s: r["sha256"] for s, r in files.items()},
        },
        job is not None,
    )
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


def _run(dest: Path, dates, job: _Job | None = None, pool=None):
    months = {
        month: _month(dest, month, targets, job, pool)
        for month, targets in dates.items()
    }
    if _inventory(dest, dates, complete=True) != SOURCE_BYTES:
        raise ValueError("G source size changed")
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


def collect(root: Path, workers: int = 4) -> dict:
    """Only this entry point may create files or use the public HTTPS client."""
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("use 1 to 4 workers")
    dest, _, dates = _layout(root)
    raw._space(dest.parent)
    dest.mkdir(exist_ok=True)
    with _exclusive(dest):
        cached = _inventory(dest, dates, complete=(dest / "source.json").exists())
        raw._space(dest, SOURCE_BYTES - cached + 10_000_000)
        raw._safe(dest / "raw").mkdir(exist_ok=True)
        job = _Job(dest)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result = _run(dest, dates, job, pool)
        return {**result, "attempts": job.attempts, "charged_bytes": job.charged}


def verify(root: Path) -> dict:
    """Offline replay of every file, clock, row and manifest. Never repair."""
    dest, _, dates = _layout(root)
    _inventory(dest, dates, complete=True)
    return _run(dest, dates)


class Archive:
    """Reuse frozen catalog metadata across months, streaming one symbol at a time."""

    def __init__(self, root: Path, *, source_sha256: str | None = None):
        self.dest, self.names, self._dates = _layout(root)
        self._folder = raw._safe(self.dest / "raw")
        payload = spot._read(_file(self.dest / "source.json"), 4_000_000)
        self.source_sha256 = raw._digest(payload)
        if source_sha256 is not None and source_sha256 != self.source_sha256:
            raise ValueError("changed G source pin")
        doc = json.loads(payload, object_pairs_hook=spot._object)
        if (
            doc["ok"] is not True
            or doc["catalog_sha256"] != CATALOG
            or doc["archives"] != ARCHIVES
            or doc["source_bytes"] != SOURCE_BYTES
            or set(doc["months"]) != set(MONTHS)
            or doc["fields"] != list(raw.FIELDS)
        ):
            raise ValueError("unverified G source")
        self._months = doc["months"]

    def items(
        self, month: str, symbols: Iterable[str] | None = None
    ) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
        """Yield (symbol, UTC month slots, FIELDS) in names order. Skip absent symbols."""
        if month not in self._dates:
            raise ValueError("expected a G month")
        selected = set(
            self.names
            if symbols is None
            else [symbols]
            if isinstance(symbols, str)
            else symbols
        )
        if not selected.issubset(self.names):
            raise ValueError("symbol outside G catalog")
        folder = raw._safe(self._folder / month)
        targets = self._dates[month]
        source = self._months[month]
        pins = _pins(folder, month, targets, source["download_sha256"])
        for t in targets:
            if t.symbol in selected:
                slots, values, record, _ = _decode(folder, t, pins[t.symbol])
                if record != source["files"][t.symbol]:
                    raise ValueError("changed G archive: " + t.name)
                yield t.symbol, slots, values


def items(
    root: Path, month: str, symbols: Iterable[str] | None = None
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    return Archive(root).items(month, symbols)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("plan", "collect", "verify"):
        sub = commands.add_parser(name, allow_abbrev=False)
        sub.add_argument("root", type=Path)
        if name == "collect":
            sub.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args(argv)
    if args.action == "collect":
        result = collect(args.root, args.workers)
    else:
        result = (plan if args.action == "plan" else verify)(args.root)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

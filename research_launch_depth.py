"""BTCUSDT USD-M futures bookDepth. Public S3 input, no spot data or orders.

python research_launch_depth.py fetch ROOT
python research_launch_depth.py verify ROOT
python research_launch_depth.py fetch-early ROOT
python research_launch_depth.py verify-early ROOT

Only fetch commands use HTTPS. A compressed checkpoint stores the last
eligible simultaneous -1%/+1% pair in each requested UTC five-minute bin.
The source exports aggregated bands, not a price-level order book.
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import re
import shutil
import sys
import time
import zlib
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import research_crossspot_data as spot
import research_launch_daily as public
import research_launch_data as launch

UNIT = 100_000_000
BASE = int(datetime(2024, 12, 29, 21, tzinfo=UTC).timestamp())
PREFIX = "data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-"
HOST = "https://" + launch.HOST + launch.BUCKET
DISK = 20_000_000
TRAFFIC = 550_000_000
FREE = 950 * 1024 * 1024
MAX_ZIP = 1_400_000
MAX_CSV = 5_000_000
MAX_XML = 40_000
INITIAL = "f4f3d9459576772235980b653d4cb1345bfd7f3e7eca937d6aa4553a8b51413b"
EMPTY = [[0, 0, 0], [0, 0, 0]]
LEVEL = re.compile(rb"(-?)1(?:\.0+)?")
VALUE = re.compile(rb"[0-9]{1,18}(?:\.[0-9]{1,8})?")
TIME = re.compile(rb"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d")


def _range(early):
    return (-29 * 42, -18 * 42) if early else (0, 103 * 42 + 36)


def _days(early):
    start, stop = _range(early)
    lo = datetime.fromtimestamp(BASE + start * 14400 - 4500, UTC).date()
    hi = datetime.fromtimestamp(BASE + (stop - 1) * 14400 - 901, UTC).date()
    return tuple(
        (lo + timedelta(days=i)).isoformat() for i in range((hi - lo).days + 1)
    )


def _epoch(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())


def _name(day):
    return f"BTCUSDT-bookDepth-{date.fromisoformat(day).isoformat()}.zip"


def _bin(t, early=False):
    index, elapsed = divmod(t - BASE + 4500, 14400)
    lo, hi = _range(early)
    if lo <= index < hi and elapsed < 3600:
        return index, elapsed // 300
    return None


def _units(raw):
    if not VALUE.fullmatch(raw):
        return 0
    whole, _, part = raw.partition(b".")
    return int(whole + part.ljust(8, b"0"))


def _csv(day, body, check):
    name = _name(day)
    if len(body) > MAX_ZIP or launch._digest(body) != spot._digest(name, check):
        raise ValueError(f"bad depth SHA or size {day}")
    with ZipFile(BytesIO(body)) as z:
        if len(z.infolist()) != 1 or z.infolist()[0].file_size > MAX_CSV:
            raise ValueError("oversized depth member")
    return spot.checked_csv(name, body, check)


def _parse(day, raw):
    lines = raw.splitlines()
    if (
        not 2 <= len(lines) <= 75_000
        or lines[0] != b"timestamp,percentage,depth,notional"
    ):
        raise ValueError("unexpected bookDepth schema")
    prefix = day.encode() + b" "
    values = {}
    for line in lines[1:]:
        if len(line) > 280:
            raise ValueError("oversized row")
        ts, level, qty, amount = line.split(b",")
        if ts not in values:
            if (
                len(ts) != 19
                or not ts.startswith(prefix)
                or not TIME.fullmatch(ts[11:])
            ):
                raise ValueError(f"unexpected bookDepth time {day} {ts!r}")
            values[ts] = [None, None]
        m = LEVEL.fullmatch(level)
        if m:
            side = 0 if m[1] else 1
            if values[ts][side] is not None:
                values[ts][side] = False
            else:
                values[ts][side] = (_units(qty), _units(amount))
    return values


def _reduce(day, raw, state, early=False):
    """Process labels in UTC order. Freeze detection uses only past observations."""
    values = _parse(day, raw)
    history = [list(r) for r in state]
    chosen = {}
    counts = Counter(labels=len(values))
    start = _epoch(day)
    distinct = [set(), set()]
    for ts in sorted(values):
        sides = values[ts]
        accept = True
        for i, key in enumerate(("bid", "ask")):
            row = sides[i]
            if row is None:
                counts["missing_" + key] += 1
                accept = False
                continue
            if row is False or min(row) <= 0:
                counts[("duplicate_" if row is False else "invalid_") + key] += 1
                accept = False
                history[i] = [0, 0, 0]
                continue
            distinct[i].add(row)
            q, n, run = history[i]
            run = min(3, run + 1) if (q, n) == row else 1
            history[i] = [*row, run]
            if run >= 3:
                counts["frozen_" + key] += 1
                accept = False
        if not all(r and min(r) > 0 for r in sides):
            continue
        (bq, bn), (aq, an) = sides
        # Compare implicit prices exactly in source units, even at 1.01/0.99.
        if an * bq <= bn * aq:
            counts["crossed"] += 1
            continue
        if 99 * an * bq > 101 * bn * aq:
            counts["too_wide"] += 1
            continue
        if accept:
            counts["valid"] += 1
            t = start + 3600 * int(ts[11:13]) + 60 * int(ts[14:16]) + int(ts[17:19])
            key = _bin(t, early)
            if key is not None:
                chosen[key] = [t, bn, an]
    counts.update(
        rejected=len(values) - counts["valid"],
        distinct_bid=len(distinct[0]),
        distinct_ask=len(distinct[1]),
        selected=len(chosen),
    )
    return list(chosen.values()), dict(counts), history


CONTROL = {
    "2024-06-09",
    "2024-06-10",
    "2024-08-25",
    "2024-12-29",
    "2024-12-30",
    "2025-06-15",
    "2026-09-06",
    "2026-10-09",
    "2026-12-26",
}


def _control(raw, state, chosen, early):
    """Independent CSV, Decimal and datetime check for predetermined source days."""
    series = {}
    for row in csv.DictReader(StringIO(raw.decode("ascii"))):
        level = Decimal(row["percentage"])
        if abs(level) != 1:
            continue
        t = int(
            datetime.fromisoformat(row["timestamp"]).replace(tzinfo=UTC).timestamp()
        )
        series.setdefault(t, {-1: [], 1: []})[int(level)].append(row)
    prior = {
        k: deque([(q, n)] * min(run, 2), maxlen=2)
        for k, (q, n, run) in zip((-1, 1), state, strict=True)
    }
    selected = {}
    lo, hi = _range(early)
    for t, pair in sorted(series.items()):
        active = []
        for sign, items in pair.items():
            if not items:
                continue
            try:
                row = items[0]
                x, y = (Decimal(row[k]) * UNIT for k in ("depth", "notional"))
                if (
                    len(items) != 1
                    or not x.is_finite()
                    or not y.is_finite()
                    or min(x, y) <= 0
                ):
                    raise ValueError("invalid side")
            except (InvalidOperation, ValueError):
                prior[sign].clear()
                continue
            if list(prior[sign]) != [(x, y), (x, y)]:
                active.append((x, y))
            prior[sign].append((x, y))
        if len(active) != 2:
            continue
        (q, n), (q2, n2) = active
        if not 1 < (n2 / q2) / (n / q) <= Decimal("1.01") / Decimal("0.99"):
            continue
        # Pick the next scheduled decision after t, using absolute UTC bins.
        k = (t - BASE) // 14400 + 1
        delta = BASE + k * 14400 - t
        if lo <= k < hi and 900 < delta <= 4500:
            selected[t // 300] = [t, int(n), int(n2)]
    if list(selected.values()) != chosen:
        raise ValueError("independent depth reduction mismatch")


class _Wire(spot.PublicFiles):
    """One fixed S3 endpoint and no implicit retries. Log each attempt first."""

    def __init__(self, job):
        super().__init__(launch.HOST)
        self.job = job

    def request(self, path, limit, *, head=False):
        if self.stop.is_set():
            raise spot.AccessStopped("depth download stopped")
        self.job.reserve(path, limit)
        connection = getattr(self.local, "conn", None)
        if connection is None:
            connection = self.local.conn = http.client.HTTPSConnection(
                self.host, timeout=35
            )
        connection.request("GET", path)
        with connection.getresponse() as res:
            if res.status != 200:
                self.stop.set()
                raise spot.AccessStopped(f"depth HTTP {res.status}")
            body = res.read(limit + 1)
            self.job.received(len(body))
            if not 0 < len(body) <= limit or res.length:
                raise ValueError("truncated or oversized S3 response")
            return body


def _allocated(n):
    return (n + 4095) // 4096 * 4096


class _Job(launch._Fetch):
    def request(self, url, limit):
        # Each transport retry goes through the same pace and byte reservation.
        # An HTTP denial sets stop and raises AccessStopped, never retried.
        for attempt in range(4):
            try:
                return super().request(url, limit)
            except (http.client.HTTPException, OSError):
                connection = getattr(self.client.local, "conn", None)
                if connection is not None:
                    connection.close()
                    self.client.local.conn = None
                if attempt == 3 or self.client.stop.is_set():
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("depth retry limit")

    def __init__(self, root):
        super().__init__(root)
        self.client = _Wire(self)
        self.ledger = launch._safe(root / "traffic.ndjson")
        self.allocated = 1_000_000 + sum(
            _allocated(p.stat().st_size)
            for p in root.rglob("*")
            if launch._safe(p).is_file() and p != self.ledger
        )
        self.check()
        self.charged = self.payload = 0
        if not self.ledger.exists():
            # Four preflight samples and 25 listing pages, including worst
            # case retry allowance. A fresh reproduction has no probe file.
            probe = launch._safe(root / "probe.json")
            if probe.exists():
                data = spot._read(probe, 10_000)
                if launch._digest(data) != INITIAL:
                    raise ValueError("changed probe")
                n = sum(
                    d["zip_bytes"] + d["checksum_bytes"]
                    for d in json.loads(data).values()
                )
                n += sum(p.stat().st_size for p in (root / "catalogs").glob("*.xml"))
                self.log([32_000_000, n, "probe"])
            else:
                self.log([0, 0, "initial"])
        for line in spot._read(self.ledger, 1_000_000).splitlines():
            cap, actual, _ = json.loads(line)
            if not (
                isinstance(cap, int)
                and isinstance(actual, int)
                and min(cap, actual) >= 0
            ):
                raise ValueError("invalid traffic entry")
            self.charged += cap
            self.payload += actual
        if not self.payload <= self.charged <= TRAFFIC:
            raise ValueError("invalid traffic totals")

    def check(self, n=0):
        if self.allocated + _allocated(n) > DISK or shutil.disk_usage(
            self.root
        ).free < FREE + _allocated(n):
            raise spot.AccessStopped("depth disk budget")

    def log(self, event):
        raw = public._pack(event) + b"\n"
        if self.ledger.exists() and self.ledger.stat().st_size + len(raw) > 1_000_000:
            raise spot.AccessStopped("too many depth requests")
        with self.ledger.open("ab") as stream:
            stream.write(raw)

    def reserve(self, path, limit):
        with self.write:
            self.check(4096)
            cap = limit + 1 + 32768
            if self.charged + cap > TRAFFIC:
                self.client.stop.set()
                raise spot.AccessStopped("depth traffic budget")
            self.log([cap, 0, path])
            self.charged += cap

    def received(self, n):
        with self.write:
            self.log([0, n, "received"])
            self.payload += n

    def save(self, path, data):
        with self.write:
            self.check(len(data))
            part = launch._safe(path.with_suffix(path.suffix + ".part"))
            if launch._safe(path).exists() or part.exists():
                raise ValueError(f"existing depth file {path.name}")
            with part.open("xb") as out:
                out.write(data)
            part.replace(path)
            self.allocated += _allocated(len(data))


def _inventory(folder, early, job=None):
    days = _days(early)
    catalogs = launch._safe(folder / "catalogs")
    if job:
        catalogs.mkdir(exist_ok=True)
    pages = {}
    sizes = {}
    for month in sorted({v[:7] for v in days}):
        prefix = PREFIX + month + "-"
        path = catalogs / (month + ".xml")
        url = "?prefix=" + prefix
        cached, data = public._obtain(path, url, MAX_XML, job)
        entries, _ = public._xml(data, prefix, "")
        previous = ""
        for row in entries:
            key = row.findtext("{*}Key") or ""
            match = re.fullmatch(
                re.escape(prefix) + r"([0-9]{2})\.zip(\.CHECKSUM)?", key
            )
            if (
                not match
                or key <= previous
                or len(row.findall("{*}Key")) != 1
                or len(row.findall("{*}Size")) != 1
            ):
                raise ValueError("unexpected BTC bookDepth key")
            day = date.fromisoformat(month + "-" + match[1]).isoformat()
            size = int(row.findtext("{*}Size") or "0")
            if not 0 < size <= (512 if match[2] else MAX_ZIP):
                raise ValueError("unsafe object size")
            previous = key
            if day in days:
                sizes[day, bool(match[2])] = size
        pages[path.name] = {"sha256": launch._digest(data), "url": HOST + url}
        if not cached and job is not None:
            job.save(path, data)
    if set(pages) != {p.name for p in catalogs.iterdir()}:
        raise ValueError("unexpected depth catalog pages")
    targets = [(d, sizes.get((d, False), 0), sizes.get((d, True), 0)) for d in days]
    if not any(z and c for _, z, c in targets):
        raise ValueError("empty depth inventory")
    doc = {"pages": pages, "days": targets}
    return targets, public._pin(folder / "catalogs.json", doc, job)


def _pull(job, target):
    day, z, c = target
    url = "/" + PREFIX + day + ".zip"
    meta = {"url": HOST + url}
    if not z or not c:
        meta.update(missing_zip=not z, missing_checksum=not c)
        return None, meta
    checksum = job.request(launch.BUCKET + url + ".CHECKSUM", c)
    digest = spot._digest(_name(day), checksum)
    body = job.request(launch.BUCKET + url, z)
    if len(body) != z or len(checksum) != c:
        raise ValueError(f"depth size mismatch {day}")
    meta.update(sha256=digest, checksum_sha256=launch._digest(checksum))
    return _csv(day, body, checksum), meta


def _block(path, target, prior):
    blob = spot._read(launch._safe(path), 15_000)
    obj = zlib.decompressobj()
    raw = obj.decompress(blob, 30_001)
    if not obj.eof or obj.unused_data or obj.unconsumed_tail or len(raw) > 30_000:
        raise ValueError("bad compressed depth day")
    doc = json.loads(raw, object_pairs_hook=spot._object)
    if (
        doc["previous"] != prior
        or doc["day"] != target[0]
        or doc["counts"]["selected"] != len(doc["chosen"])
    ):
        raise ValueError("changed depth checkpoint")
    return doc, launch._digest(blob)


def _folder(root, early):
    return launch._safe(root / "early") if early else root


def fetch(root: Path, *, early=False, workers=5):
    if not 1 <= workers <= 8:
        raise ValueError("use 1 to 8 workers")
    root = public._base(root)
    folder = _folder(root, early)
    folder.mkdir(parents=True, exist_ok=True)
    job = _Job(root)
    targets, previous = _inventory(folder, early, job)
    dest = launch._safe(folder / "days")
    dest.mkdir(exist_ok=True)
    state = EMPTY
    offset = 0
    for target in targets:
        path = launch._safe(dest / (target[0] + ".z"))
        if not path.exists():
            break
        doc, previous = _block(path, target, previous)
        state = doc["state"]
        offset += 1
    if len(list(dest.iterdir())) != offset:
        raise ValueError("incomplete or unexpected depth checkpoints")
    todo = targets[offset:]
    cap = sum(z + c + 65538 for _, z, c in todo if z and c)
    if job.charged + cap > TRAFFIC:
        raise spot.AccessStopped("insufficient depth traffic allowance")
    print(
        "days",
        len(targets),
        "reused",
        offset,
        "remaining payload",
        sum(z + c for _, z, c in todo if z and c),
        flush=True,
    )
    queue = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            future = iter(todo)
            for _ in range(min(workers, len(todo))):
                queue.append(pool.submit(_pull, job, next(future)))
            for i, target in enumerate(todo, offset + 1):
                day = target[0]
                raw, meta = queue.popleft().result()
                upcoming = next(future, None)
                if upcoming:
                    queue.append(pool.submit(_pull, job, upcoming))
                checked = False
                if raw is None:
                    chosen, counts = [], {"selected": 0}
                else:
                    chosen, counts, new_state = _reduce(day, raw, state, early)
                    if day in CONTROL:
                        _control(raw, state, chosen, early)
                        checked = True
                    state = new_state
                doc = {
                    "day": day,
                    "previous": previous,
                    "source": meta,
                    "chosen": chosen,
                    "counts": counts,
                    "state": state,
                    "control": checked,
                }
                blob = zlib.compress(public._pack(doc))
                job.save(dest / (day + ".z"), blob)
                previous = launch._digest(blob)
                if i % 20 == 0 or i == len(targets):
                    print(
                        i,
                        day,
                        "payload",
                        job.payload,
                        "charged",
                        job.charged,
                        flush=True,
                    )
        except BaseException:
            job.client.stop.set()
            for task in queue:
                task.cancel()
            raise
    doc = {"last_sha256": previous, "days": len(targets)}
    public._pin(folder / "download.json", doc, job)
    return {**doc, "payload": job.payload, "charged": job.charged}


def _matrix(rows, early):
    lo, hi = _range(early)
    values = np.full((hi - lo, 12, 2), np.nan)
    last = -1
    for t, bid, ask in rows:
        key = _bin(t, early)
        if (
            key is None
            or t <= last
            or any(type(v) is not int for v in (t, bid, ask))
            or not 0 < min(bid, ask) <= max(bid, ask) < 10**26
        ):
            raise ValueError("invalid depth observation")
        last = t
        i, j = key
        if not np.isnan(values[i - lo, j, 0]):
            raise ValueError("duplicate depth bin")
        values[i - lo, j] = [(bid - ask) / (bid + ask), (bid + ask) / UNIT]
    result = np.full((hi - lo, 3), np.nan, dtype="<f8")
    result[:, 2] = np.isfinite(values[:, :, 0]).sum(axis=1)
    usable = result[:, 2] >= 10
    result[usable, :2] = np.nanmedian(values[usable], axis=1)
    return result


def _check_day(doc, target, early):
    day, z, c = target
    meta = doc["source"]
    counts = doc["counts"]
    start = _epoch(day)
    if meta["url"] != HOST + "/" + PREFIX + day + ".zip":
        raise ValueError("changed source URL")
    if not z or not c:
        if (
            doc["chosen"]
            or meta["missing_zip"] != (not z)
            or meta["missing_checksum"] != (not c)
        ):
            raise ValueError("unexpected data for missing archive")
        return
    if not all(
        re.fullmatch("[a-f0-9]{64}", meta[k]) for k in ("sha256", "checksum_sha256")
    ):
        raise ValueError("invalid depth pins")
    if (
        doc["control"] != (day in CONTROL)
        or counts.get("valid", 0) + counts["rejected"] != counts["labels"]
        or not 0 <= counts["selected"] <= min(72, counts.get("valid", 0))
        or any(
            not start <= r[0] < start + 86400 or _bin(r[0], early) is None
            for r in doc["chosen"]
        )
    ):
        raise ValueError("inconsistent depth checkpoint")


def verify(root: Path, *, early=False):
    """Offline replay of the pinned per-day reductions, including UTC boundaries."""
    root = public._base(root)
    folder = _folder(root, early)
    targets, catalog_sha = _inventory(folder, early)
    previous = catalog_sha
    days = {}
    counts = Counter()
    absent = []
    control = []
    rows = []
    source_bytes = 0
    dest = launch._safe(folder / "days")
    if {p.name for p in dest.iterdir()} != {day + ".z" for day, _, _ in targets}:
        raise ValueError("missing or foreign depth checkpoint")
    for target in targets:
        day, z, c = target
        doc, previous = _block(dest / (day + ".z"), target, previous)
        _check_day(doc, target, early)
        if z and c:
            source_bytes += z + c
        else:
            absent.append(day)
        if doc["control"]:
            control.append(day)
        rows.extend(doc["chosen"])
        counts.update(doc["counts"])
        days[day] = {
            "sha256": previous,
            "source": doc["source"],
            "counts": doc["counts"],
        }
    end = {"last_sha256": previous, "days": len(targets)}
    download = public._pin(folder / "download.json", end, None)
    data = _matrix(rows, early)
    lo, hi = _range(early)
    body = data.tobytes(order="C")
    if int(data[:, 2].sum()) != counts["selected"]:
        raise ValueError("wrong number of depth bins")
    report = {
        "ok": True,
        "source": "Binance USD-M BTCUSDT futures bookDepth",
        "issue": "https://github.com/binance/binance-public-data/issues/496",
        "timestamp": "UTC seconds as labelled, publication latency unknown",
        "filter": "Exact simultaneous -1 bid and +1 ask. Reject duplicates, absent or nonpositive levels, unchanged side from repetition 3, and price ratios outside (1,101/99]. Counts can overlap.",
        "window": "12 bins in [decision-75m,decision-15m). Last accepted pair per bin. Two separate medians with at least 10 bins.",
        "fields": ["imbalance", "total", "count"],
        "first_week": lo // 42,
        "last_week": (hi - 1) // 42,
        "first_utc": BASE + lo * 14400,
        "last_utc": BASE + (hi - 1) * 14400,
        "decisions": len(data),
        "valid_decisions": int(np.isfinite(data[:, 0]).sum()),
        "valid_bins_histogram": np.bincount(
            data[:, 2].astype(int), minlength=13
        ).tolist(),
        "expected_bins": 12 * len(data),
        "missing_bins": 12 * len(data) - counts["selected"],
        "source_bytes": source_bytes,
        "catalog_sha256": catalog_sha,
        "download_sha256": download,
        "matrix_sha256": launch._digest(body),
        "archives": len(days) - len(absent),
        "absent_days": absent,
        "independent_checks": control,
        "labels_without_valid_pairs": [
            d
            for d, v in days.items()
            if d not in absent and not v["counts"].get("valid")
        ],
        "counts": dict(counts),
        "days": days,
    }
    matrix = launch._safe(folder / "weeks.f64")
    path = launch._safe(folder / "verification.json")
    if (matrix.exists() or path.exists()) and spot._read(matrix, len(body)) != body:
        raise ValueError("changed depth matrix")
    if path.exists():
        public._pin(path, report, None)
    else:
        job = _Job(root)
        if not matrix.exists():
            job.save(matrix, body)
        public._pin(path, report, job)
    return report


def load(root: Path, w: int) -> np.ndarray:
    """Return the week's immutable source reduction as a writable float64 copy."""
    if isinstance(w, bool) or not isinstance(w, (int, np.integer)):
        raise TypeError("expected integer week")
    w = int(w)
    early = w < 0
    lo, hi = _range(early)
    if not lo <= 42 * w < hi:
        raise ValueError("depth week outside -29..-19 or 0..103")
    root = public._base(root)
    folder = _folder(root, early)
    report = launch._read_json(launch._safe(folder / "verification.json"))
    body = spot._read(folder / "weeks.f64", (hi - lo) * 24)
    if (
        report["ok"] is not True
        or report["first_week"] != lo // 42
        or report["last_week"] != (hi - 1) // 42
        or report["fields"] != ["imbalance", "total", "count"]
        or report["decisions"] != hi - lo
        or report["matrix_sha256"] != launch._digest(body)
        or len(body) != (hi - lo) * 24
        or report["download_sha256"]
        != launch._digest(spot._read(folder / "download.json", 4000))
        or report["catalog_sha256"]
        != launch._digest(spot._read(folder / "catalogs.json", 500_000))
    ):
        raise ValueError("invalid depth snapshot")
    begin = 42 * w - lo
    data = (
        np.frombuffer(body, dtype="<f8")
        .reshape(-1, 3)[begin : begin + 42]
        .astype(np.float64, copy=True)
    )
    count = data[:, 2]
    ok = count >= 10
    if (
        not np.isfinite(count).all()
        or not np.all((count >= 0) & (count <= 12) & (count == np.floor(count)))
        or not np.isnan(data[~ok, :2]).all()
        or not np.isfinite(data[ok, :2]).all()
        or np.any(np.abs(data[ok, 0]) > 1)
        or np.any(data[ok, 1] <= 0)
    ):
        raise ValueError("invalid depth statistics")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command", choices=["fetch", "fetch-early", "verify", "verify-early"]
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        early = args.command.endswith("-early")
        if args.command.startswith("fetch"):
            result = fetch(args.root, early=early, workers=args.workers)
        else:
            report = verify(args.root, early=early)
            result = {
                k: v
                for k, v in report.items()
                if k not in {"days", "labels_without_valid_pairs"}
            }
    except (*launch.ERRORS, KeyError, TypeError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr, flush=True)
        return 1
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

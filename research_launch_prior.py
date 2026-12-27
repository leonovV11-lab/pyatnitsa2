"""Earlier 11-week evaluation panels from pinned public 5m spot catalogs.

python research_launch_prior.py plan V6
python research_launch_prior.py build V6 --workers 6
python research_launch_prior.py verify V6

Only build contacts S3. No ZIP or extracted CSV is written to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from urllib.parse import quote

import numpy as np

import research_crossspot_data as spot
import research_launch_data as raw
from research_launch_panel import (
    COLUMNS,
    LENGTH,
    WEEK,
    build_week,
    load_week,
    mark_data,
    read_npz,
    save_week,
    start,
    weekfile,
)
from research_launch_paths import WINDOW
from research_launch_verify import audit_week

FIRST, STOP = -29, -18
MONTHS = ("2024-06", "2024-07", "2024-08")
CATALOG = "bc2455e0e6b6f5fe36c17e44d3bcdfd25c7bd62d08376ced8f4077c987e02056"
NETWORK = 400_000_000
STORAGE = 130_000_000
RESERVE = 950_000_000
FUTURE = 30_000_000


@dataclass(frozen=True)
class Target:
    symbol: str
    month: str
    packed: int
    checksum: int

    @property
    def name(self):
        return f"{self.symbol}-5m-{self.month}.zip"

    @property
    def size(self):
        return self.packed + self.checksum


def members(inventory, month):
    if month not in MONTHS:
        raise ValueError("not an earlier panel month")
    items = []
    for symbol, (_, files) in sorted(inventory.items()):
        name = f"{symbol}-5m-{month}.zip"
        checksum = name + ".CHECKSUM"
        if (name in files) != (checksum in files):
            raise ValueError("unpaired ZIP or checksum for " + name)
        if name in files:
            items.append(Target(symbol, month, files[name], files[checksum]))
    return items


def plan(v: Path):
    inventory, digest = raw._inventory(raw._safe(v / "raw"))
    if digest != CATALOG or len(inventory) != 794:
        raise ValueError("earlier panel requires original catalogs")
    dates = {month: members(inventory, month) for month in MONTHS}
    counts = {m: len(items) for m, items in dates.items()}
    size = sum(t.size for items in dates.values() for t in items)
    if sum(counts.values()) != 1158 or size > NETWORK:
        raise ValueError("wrong archive count or size")
    return (
        tuple(sorted(inventory)),
        dates,
        {"catalog_sha256": digest, "archives": counts, "source_bytes": size},
    )


class _Connection(http.client.HTTPSConnection):
    """Apply the shared gate to every HTTP attempt, including client retries."""

    def __init__(self, job):
        super().__init__(raw.HOST, timeout=25)
        self.job = job
        self.maximum = 0

    def request(self, *args, **kw):
        self.job.permit(self.maximum)
        return super().request(*args, **kw)


class Job(raw._Fetch):
    def __init__(self, root):
        super().__init__(root)
        self.charged = 0
        self.attempts = 0

    def permit(self, maximum):
        with self.pace:
            # The archive client probes at most one byte past the expected size.
            if self.client.stop.is_set() or self.charged + maximum + 1 > NETWORK:
                self.client.stop.set()
                raise raw.AccessStopped(
                    "earlier capture stopped or byte ceiling reached"
                )
            time.sleep(max(0.0, self.last + 0.055 - time.monotonic()))
            if self.client.stop.is_set():
                raise raw.AccessStopped("earlier capture stopped")
            self.last = time.monotonic()
            self.charged += maximum + 1
            self.attempts += 1

    def request(self, url, limit):
        connection = getattr(self.client.local, "conn", None)
        if connection is None:
            connection = self.client.local.conn = _Connection(self)
        connection.maximum = limit
        response = self.client.request(url, limit)
        if not response or len(response) != limit:
            raise ValueError("listed object missing or wrong size")
        return response


def decode(job, target):
    url = raw.BUCKET + "/" + quote(raw._prefix(target.symbol) + target.name)
    checksum = job.request(url + ".CHECKSUM", target.checksum)
    if len(checksum) != target.checksum:
        raise ValueError("checksum size differs from pinned listing")
    sha = spot._digest(target.name, checksum)
    packed = job.request(url, target.packed)
    if len(packed) != target.packed:
        raise ValueError("ZIP size differs from pinned listing")
    data = spot.checked_csv(target.name, packed, checksum)
    repeats = []
    slots, values = raw._parse(data, target.month, duplicates=repeats)
    return (
        slots,
        values,
        {
            "sha256": sha,
            "checksum_sha256": raw._digest(checksum),
            "rows": len(slots),
            "repeated": len(repeats),
        },
    )


@dataclass
class Block:
    first: int
    names: tuple[str, ...]
    grid: np.ndarray

    @property
    def end(self):
        return self.first + len(self.grid)

    def suffix(self, first):
        if not self.first <= first < self.end:
            raise ValueError("invalid month carry")
        return Block(first, self.names, self.grid[first - self.first :].copy())


def window(names, blocks, first, length=LENGTH):
    """Align only the overlapping months. Preserve missing marks as NaN."""
    use = [b for b in blocks if b.first < first + length and b.end > first]
    if not use or length <= 0 or first < use[0].first or use[-1].end < first + length:
        raise ValueError("window not covered")
    if any(a.end != b.first for a, b in pairwise(use)):
        raise ValueError("gap or overlap between month blocks")
    symbols = sorted(set().union(*(b.names for b in use)))
    positions = {s: j for j, s in enumerate(symbols)}
    ids = np.array([i for i, s in enumerate(names) if s in positions], np.int32)
    if [names[i] for i in ids] != symbols:
        raise ValueError("unexpected symbol or ordering")
    x = np.full((length, len(ids), 9), np.nan)
    for block in use:
        if len(set(block.names)) != len(block.names) or block.grid.shape != (
            len(block.grid),
            len(block.names),
            9,
        ):
            raise ValueError("unexpected month shape")
        left, right = max(first, block.first), min(first + length, block.end)
        for j, s in enumerate(block.names):
            x[left - first : right - first, positions[s]] = block.grid[
                left - block.first : right - block.first, j
            ]
    return ids, x


def subset(rows):
    """Fixed storage superset over all liquid rows, independent of labels."""

    def column(name):
        return rows["features"][:, COLUMNS.index(name)]

    return (
        (column("r4h") <= -0.02)
        & (column("residual_4h") <= -0.02)
        & (column("r15m") > 0)
        & (column("flow_change") > 0)
        & (column("r1h") <= 0.01)
    )


def sparse(rows, ids, x):
    keep = subset(rows)
    ticks = rows["tick"][keep]
    assets = rows["asset"][keep]
    cols = np.searchsorted(ids, assets)
    if np.any(cols >= len(ids)) or not np.array_equal(ids[cols], assets):
        raise ValueError("unmatched asset in future slice")
    bars = np.empty((len(ticks), WINDOW, 9))
    for j, (t, col) in enumerate(zip(ticks, cols, strict=True)):
        start = WEEK + int(t)
        bars[j] = x[start : start + WINDOW, col]
    return {"tick": ticks, "asset": assets, "bars": bars}


def space(root, extra):
    used = sum(p.stat().st_size for p in root.rglob("*") if raw._safe(p).is_file())
    if used + extra > STORAGE or shutil.disk_usage(root).free < RESERVE + extra:
        raise raw.AccessStopped("earlier panel storage or disk reserve exceeded")
    return used


def month_grid(job, pool, month, items):
    first, count = raw._calendar(month)
    block = Block(
        first // 300,
        tuple(t.symbol for t in items),
        np.full((count, len(items), 9), np.nan),
    )

    def fill(j):
        # Each worker owns just one column. Futures return only compact metadata.
        slots, values, proof = decode(job, items[j])
        block.grid[slots, j] = values
        return False, proof

    proofs = job.run(pool, month, range(len(items)), fill)
    return block, {s: proofs[j] for j, s in enumerate(block.names)}


def digest(path):
    with raw._safe(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def output_paths(root, w):
    name = weekfile(w)
    study = raw._safe(root / "study")
    return {k: raw._safe(study / k) / name for k in ("panel", "mark")} | {
        "future": raw._safe(root / "future") / name
    }


def store(root, path, payload):
    space(root, len(payload))
    part = raw._safe(path.with_suffix(path.suffix + ".part"))
    if raw._safe(path).exists() or part.exists():
        raise ValueError("refusing to overwrite prior artifacts")
    with part.open("xb") as stream:
        stream.write(payload)
    part.replace(path)


def pack_week(root, w, names, ids, x):
    rows = build_week(x, ids, len(names))
    check = audit_week(w, rows, ids, x)
    # This subset is selected only after the complete panel has been audited.
    future = sparse(rows, ids, x)
    files = output_paths(root, w)
    buffer = BytesIO()
    np.savez_compressed(buffer, **future)
    payload = buffer.getvalue()
    old = sum(p.stat().st_size for p in (root / "future").glob("*.npz"))
    if old + len(payload) > FUTURE:
        raise raw.AccessStopped(f"future slices exceed 30 MB at week {w}")
    # Allow for NPZ headers, deflate expansion and directory metadata.
    estimate = sum(a.nbytes for a in rows.values()) + WEEK * len(ids) * 8
    space(root, len(payload) + estimate + estimate // 50 + 1_000_000)
    save_week(root / "study", w, names, ids, x, rows)
    store(root, files["future"], payload)
    saved = load_week(root / "study", w)
    marks = mark_data(root / "study", w)
    selected = read_npz(files["future"])
    np.testing.assert_array_equal(marks["ids"], ids)
    np.testing.assert_array_equal(marks["marks"], x[WEEK : WEEK * 2, :, 3])
    for original, restored in ((rows, saved), (future, selected)):
        for k, v in original.items():
            np.testing.assert_array_equal(restored[k], v)
    return {
        "audit": check,
        "rows": len(rows["tick"]),
        "sparse": len(future["tick"]),
        "sha256": {k: digest(p) for k, p in files.items()},
    }


def left(w):
    return int(start(w - 1).timestamp()) // 300


def build(v: Path, workers=6):
    if not 1 <= workers <= 8:
        raise ValueError("expected 1 to 8 workers")
    names, dates, info = plan(v)
    root = raw._safe(v / "prior11")
    if root.exists() and any(root.iterdir()):
        raise ValueError("use an empty prior11 directory or offline verify")
    root.mkdir(exist_ok=True)
    space(root, 0)
    (root / "future").mkdir()
    job = Job(root)
    w = FIRST
    previous = None
    proofs = {}
    weekly = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for month, items in dates.items():
            space(root, 0)
            current, proofs[month] = month_grid(job, pool, month, items)
            while w < STOP and left(w) + LENGTH <= current.end:
                ids, x = window(
                    names,
                    [current] if previous is None else [previous, current],
                    left(w),
                )
                weekly[str(w)] = pack_week(root, w, names, ids, x)
                del ids, x
                print(
                    "stored",
                    w,
                    "future bytes",
                    sum(p.stat().st_size for p in (root / "future").glob("*.npz")),
                    flush=True,
                )
                w += 1
                if w == STOP or left(w) >= current.first:
                    previous = None
            previous = current.suffix(left(w)) if w < STOP else None
            del current
    if w != STOP:
        raise ValueError("unprocessed weekly panels")
    report = {
        "source": info,
        "months": proofs,
        "weeks": weekly,
        "first": FIRST,
        "stop": STOP,
    }
    store(
        root,
        root / "audit.json",
        json.dumps(
            report, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode(),
    )
    print("HTTP attempts", job.attempts, "budgeted bytes", job.charged, flush=True)
    return verify(v)


def check_closes(future, marks, later):
    """Rejoin spillover by global ID, including a missing next-week series."""
    cols = np.searchsorted(marks["ids"], future["asset"])
    np.testing.assert_array_equal(marks["ids"][cols], future["asset"])
    for i, (t, j) in enumerate(zip(future["tick"], cols, strict=True)):
        length = min(WINDOW, WEEK - int(t))
        closes = future["bars"][i, :, 3]
        np.testing.assert_array_equal(
            closes[:length], marks["marks"][t : t + length, j]
        )
        if later is None or length == WINDOW:
            continue
        k = future["asset"][i]
        col = np.searchsorted(later["ids"], k)
        if col < len(later["ids"]) and later["ids"][col] == k:
            other = later["marks"][: WINDOW - length, col]
        else:
            other = np.full(WINDOW - length, np.nan)
        np.testing.assert_array_equal(closes[length:], other)


def verify(v: Path):
    """Check all sealed output bytes and sparse keys without network access."""
    names, dates, info = plan(v)
    root = raw._safe(v / "prior11")
    report = raw._read_json(root / "audit.json")
    if (
        report["source"] != info
        or set(report["months"]) != set(dates)
        or (report["first"], report["stop"]) != (FIRST, STOP)
        or set(report["weeks"]) != {str(w) for w in range(FIRST, STOP)}
    ):
        raise ValueError("unexpected earlier coverage")
    for month, targets in dates.items():
        proofs = report["months"][month]
        if set(proofs) != {t.symbol for t in targets}:
            raise ValueError("unexpected archive membership")
        for proof in proofs.values():
            if not (
                0 < proof["rows"] <= raw._calendar(month)[1]
                and all(
                    re.fullmatch("[0-9a-f]{64}", proof[k])
                    for k in ("sha256", "checksum_sha256")
                )
            ):
                raise ValueError("invalid archive proof")
    future_bytes = 0
    count = 0
    for w in range(FIRST, STOP):
        proof = report["weeks"][str(w)]
        paths = output_paths(root, w)
        if {k: digest(path) for k, path in paths.items()} != proof["sha256"]:
            raise ValueError(f"changed artifact in week {w}")
        rows = load_week(root / "study", w)
        marks = mark_data(root / "study", w)
        if tuple(rows["names"]) != names or len(rows["tick"]) != proof["rows"]:
            raise ValueError("weekly dictionary or count changed")
        future = read_npz(paths["future"])
        selected = subset(rows)
        for k in ("tick", "asset"):
            np.testing.assert_array_equal(future[k], rows[k][selected])
        n = int(selected.sum())
        if proof["sparse"] != n or future["bars"].shape != (n, WINDOW, 9):
            raise ValueError("unexpected sparse width")
        later = mark_data(root / "study", w + 1) if w + 1 < STOP else None
        check_closes(future, marks, later)
        count += n
        future_bytes += paths["future"].stat().st_size
    if future_bytes > FUTURE:
        raise ValueError("oversized future set")
    return {
        **info,
        "first": FIRST,
        "stop": STOP,
        "weeks": STOP - FIRST,
        "symbols": len(names),
        "sparse": count,
        "future_bytes": future_bytes,
        "stored_bytes": space(root, 0),
        "audit_sha256": digest(root / "audit.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("plan", "build", "verify"))
    parser.add_argument("v6", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.v6.absolute()
    for p in (*root.parents, root):
        raw._safe(p)
    if args.action == "build":
        result = build(root, args.workers)
    elif args.action == "verify":
        result = verify(root)
    else:
        result = plan(root)[2]
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

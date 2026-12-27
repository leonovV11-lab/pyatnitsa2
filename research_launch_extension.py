"""V10 fixed six-day spot panel. Only fetch contacts the public archive.

python research_launch_extension.py fetch V6 --workers 8
python research_launch_extension.py build V6
python research_launch_extension.py verify V6
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import research_crossspot_data as spot
import research_launch_daily as daily
import research_launch_data as raw
from research_launch_panel import (
    LENGTH,
    STEP,
    WEEK,
    build_week,
    load_week,
    mark_data,
    save_week,
    stamp,
    start,
    weekfile,
)
from research_launch_paths import WINDOW
from research_launch_verify import audit_week

DATES = tuple(f"2026-12-{n}" for n in range(22, 27))
CALENDAR = daily.DAYS + DATES
CATALOG_SHA = "12184ba60f04f9d102d00ebe0230a5dc5ddd92fe3761bbe89e6b259aecaf6ba3"
LIMIT = 90_000_000
NUMBER = 103
LENGTH_D = 6 * 288
START_SLOT = (int(start(NUMBER).timestamp()) - raw._calendar("2026-12")[0]) // 300
END_SLOT = START_SLOT + LENGTH_D


def inventory(v: Path):
    """Read the frozen listings locally and return only the original universe."""
    folder = daily._base(v / "extra" / "daily")
    data = spot._read(folder / "catalogs.json", 4_000_000)
    if raw._digest(data) != CATALOG_SHA:
        raise ValueError("changed December catalog manifest")
    doc = json.loads(data)
    names = tuple(doc["fixed_symbols"])
    daily._names(names)
    catalogs = raw._safe(folder / "catalogs")
    symbols = sorted(set(names).union(doc["daily_only"]))
    if (
        len(names) != 794
        or tuple(sorted(names)) != names
        or set(doc["catalogs"]) != set(symbols)
        or {p.name for p in catalogs.iterdir()} != {s + ".xml" for s in symbols}
    ):
        raise ValueError("unexpected December catalog inventory")
    targets = []
    for s in symbols:
        _, (sha, files) = daily._listing(folder, s, None, dates=DATES)
        if sha != doc["catalogs"][s]:
            raise ValueError(f"changed December catalog for {s}")
        if s in names:
            targets.extend(files)
    if {day for _, day, _, _ in targets} != set(DATES):
        raise ValueError("incomplete dates in December catalogs")
    summary = {
        k: doc[k]
        for k in ("daily_only", "fixed_only", "symbols_indexed", "fixed_symbols")
    }
    summary.update(catalog_sha256=CATALOG_SHA, dates=list(DATES))
    return names, targets, summary


def fetch(v: Path, workers: int = 8):
    if not 1 <= workers <= 8:
        raise ValueError("expected 1 to 8 workers")
    _, targets, summary = inventory(v)
    root = daily._base(v / "stub10")
    root.mkdir(exist_ok=True)
    folder = raw._safe(root / "daily")
    folder.mkdir(exist_ok=True)
    job = daily._Job(root)
    # There is room for the entire transfer and its manifest, even on resume.
    reserve = sum(z + c for _, _, z, c in targets) + 1_000_000
    if job.size + reserve > LIMIT:
        raise spot.AccessStopped("six-day archive size limit")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return daily._fetch_files(job, pool, folder, targets, summary, dates=DATES)


def warm(names, previous, additional):
    old, grid = previous
    use = set(old).union(additional)
    if (
        grid.shape != (daily.BARS, len(old), 9)
        or len(set(names)) != len(names)
        or len(set(old)) != len(old)
        or not use.issubset(names)
        or not 0 <= START_SLOT - WEEK < START_SLOT < daily.BARS < END_SLOT
    ):
        raise ValueError("invalid history, symbols or dates")
    ids = np.asarray([j for j, name in enumerate(names) if name in use], np.int32)
    position = {names[k]: j for j, k in enumerate(ids)}
    x = np.full((LENGTH, len(ids), 9), np.nan)
    left = START_SLOT - WEEK
    for j, symbol in enumerate(old):
        x[: daily.BARS - left, position[symbol]] = grid[left:, j]
    return ids, x


def insert(x, column, slots, values):
    if (
        len(slots) == 0
        or slots[0] < daily.BARS
        or slots[-1] >= len(CALENDAR) * 288
        or np.any(np.diff(slots) <= 0)
        or values.shape != (len(slots), 9)
    ):
        raise ValueError("extension clock overlaps history or exceeds archive")
    used = int(np.searchsorted(slots, END_SLOT))
    x[slots[:used] - START_SLOT + WEEK, column] = values[:used]
    return used


def trim(rows):
    keep = rows["tick"] < LENGTH_D
    out = {k: v[keep] for k, v in rows.items() if k != "coverage"}
    coverage = rows["coverage"].copy()
    coverage[LENGTH_D // STEP :] = 0
    out["coverage"] = coverage
    return out


def persist(study, names, ids, x, *, verify):
    if x.shape != (LENGTH, len(ids), 9) or not np.isnan(x[WEEK + LENGTH_D :]).all():
        raise ValueError("post-cutoff data in December panel")
    full = build_week(x, ids, len(names))
    check = audit_week(NUMBER, full, ids, x)
    rows = trim(full)
    files = {
        d: raw._safe(raw._safe(study / d) / weekfile(NUMBER)) for d in ("mark", "panel")
    }
    if not verify and not any(p.exists() for p in files.values()):
        save_week(study, NUMBER, names, ids, x, rows)
    loaded = load_week(study, NUMBER)
    if set(loaded) != set(rows).union({"week", "columns", "names"}):
        raise ValueError("unexpected panel fields")
    np.testing.assert_array_equal(loaded["names"], names)
    for k, v in rows.items():
        np.testing.assert_array_equal(loaded[k], v)
    marks = mark_data(study, NUMBER)
    np.testing.assert_array_equal(marks["ids"], ids)
    np.testing.assert_array_equal(marks["marks"], x[WEEK : WEEK * 2, :, 3])
    ticks = rows["tick"]
    return {
        "before_trim": check,
        "boundary_rows_removed": int(np.sum(full["tick"] == LENGTH_D)),
        "rows": len(ticks),
        "observed_ticks": len(np.unique(ticks)),
        "rows_with_full_window": int(np.sum(ticks + WINDOW < LENGTH_D)),
        "sha256": {k: raw._digest(p.read_bytes()) for k, p in files.items()},
    }


def grouped(folder, targets):
    expected = {day: set() for day in DATES}
    by_name = defaultdict(list)
    for item in targets:
        symbol, day, _, _ = item
        if day not in expected:
            raise ValueError("unexpected UTC date in target inventory")
        by_name[symbol].append(item)
        name = daily._filename(symbol, day)
        expected[day].update((name, name + ".CHECKSUM"))
    if {p.name for p in folder.iterdir() if p.is_dir()} != set(DATES):
        raise ValueError("unexpected daily directories")
    for day, files in expected.items():
        if {p.name for p in raw._safe(folder / day).iterdir()} != files:
            raise ValueError("missing or extra files for " + day)
    return by_name


def check_report(root, report, *, verify):
    path = raw._safe(root / "audit.json")
    payload = daily._pack(report)
    if verify or path.exists():
        daily._pin(path, report, None)
    else:
        size = daily._size(root)
        if size + len(payload) > LIMIT:
            raise ValueError("extension exceeds disk limit")
        daily._store(root, size, path, payload)
    return raw._digest(payload)


def matrix(v, names, folder, targets, pins):
    previous = daily._base(v / "extra" / "daily")
    grouped_targets = grouped(folder, targets)
    ids, x = warm(names, daily.december(previous, names), grouped_targets)
    columns = {names[k]: j for j, k in enumerate(ids)}
    days = Counter(t[1] for t in targets)
    seen = np.zeros(len(CALENDAR), dtype=np.int64)
    used = zero = 0
    for symbol, objects in grouped_targets.items():
        slots, values, _ = daily._decode(folder, objects, pins, calendar=CALENDAR)
        seen += np.bincount(slots // 288, minlength=len(CALENDAR))
        n = insert(x, columns[symbol], slots, values)
        used += n
        zero += int(np.sum(values[:n, 4] == 0))
    source = {
        "old_verification_sha256": raw._digest(
            spot._read(previous / "verification.json", 4_000_000)
        ),
        "old_download_sha256": raw._digest(
            spot._read(previous / "download.json", 4_000_000)
        ),
        "archives": len(targets),
        "per_day": {
            d: {"archives": days[d], "rows": int(seen[CALENDAR.index(d)])}
            for d in DATES
        },
        "archive_gaps": len(targets) * 288 - int(seen.sum()),
        "extension_rows_kept": used,
        "extension_zero_volume_rows_kept": zero,
        "archive_rows_at_or_after_cutoff_excluded": int(seen.sum()) - used,
        "extension_symbols": len(grouped_targets),
        "warmup_rows": int(np.isfinite(x[:WEEK, :, 3]).sum()),
        "marks_observed": int(np.isfinite(x[WEEK : WEEK + LENGTH_D, :, 3]).sum()),
    }
    return ids, x, source


def build(v: Path, *, verify=False):
    """Rebuild entirely offline. Verification never replaces a captured file."""
    names, targets, summary = inventory(v)
    root = daily._base(v / "stub10")
    folder = raw._safe(root / "daily")
    pins, digest = daily._download(folder, targets, summary)
    ids, x, source = matrix(v, names, folder, targets, pins)
    study = raw._safe(root / "study")
    checks = persist(study, names, ids, x, verify=verify)
    report = {
        "week": NUMBER,
        "symbols": len(names),
        "mark_columns": len(ids),
        "catalog_sha256": CATALOG_SHA,
        "download_sha256": digest,
        "start_msk": stamp(NUMBER, 0),
        "stop_exclusive_msk": stamp(NUMBER, LENGTH_D),
        "warmup_msk": stamp(NUMBER, -WEEK),
        "bars": LENGTH_D,
        "last_decision_msk": stamp(NUMBER, LENGTH_D - STEP),
        "last_complete_decision_msk": stamp(
            NUMBER, ((LENGTH_D - WINDOW - 1) // STEP) * STEP
        ),
        "complete_ticks": len(range(0, LENGTH_D - WINDOW, STEP)),
        "source": source,
        **checks,
    }
    audit_hash = check_report(root, report, verify=verify)
    return {**report, "audit_sha256": audit_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("fetch", "build", "verify"))
    parser.add_argument("v6", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.action == "fetch":
        result = fetch(args.v6, args.workers)
    else:
        result = build(args.v6, verify=args.action == "verify")
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

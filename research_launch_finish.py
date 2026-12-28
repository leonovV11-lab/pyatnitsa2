"""Seal the last missing Moscow day of week 103 in a separate archive.

python research_launch_finish.py plan ROOT
python research_launch_finish.py collect ROOT
python research_launch_finish.py build ROOT
python research_launch_finish.py verify ROOT

Plan reads only public XML listings. Collect uses only the pinned ZIPs and
their checksums. Matrix construction, build and verification are offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np

import research_launch_daily as daily
import research_launch_data as raw
import research_launch_extension as ext
from research_launch_panel import WEEK, mark_data, safe_npz, stamp, weekfile

DAY = "2026-12-27"
NUMBER = ext.NUMBER
CALENDAR = ext.CALENDAR + (DAY,)
STUB_SHA = "ac453a2caf6c27c842a0bbdc9193147ce211e6abbd3956ff137b1243ce517742"
UTC_SPLIT = 26 * 288
STOP = ext.START_SLOT + WEEK
OFFSET = ext.START_SLOT - WEEK
CUT = WEEK + ext.LENGTH_D
ACTIVE = "BTCUSDT"


def _sha(path):
    with raw._safe(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def previous(root):
    """Require the exact six-day capture, without loading any outcome labels."""
    folder = daily._base(root / "stub10")
    path = folder / "audit.json"
    if _sha(path) != STUB_SHA:
        raise ValueError("six-day audit changed")
    report = raw._read_json(path)
    names, targets, summary = ext.inventory(root)
    pins, digest = daily._download(raw._safe(folder / "daily"), targets, summary)
    if (
        digest != report["download_sha256"]
        or len(names) != 794
        or report["catalog_sha256"] != ext.CATALOG_SHA
    ):
        raise ValueError("old catalog or ZIP pins changed")
    for label in ("panel", "mark"):
        directory = daily._base(folder / "study" / label)
        if _sha(directory / weekfile(NUMBER)) != report["sha256"][label]:
            raise ValueError("six-day output changed")
    return names, targets, pins, report


def _prefix(symbol):
    return daily._prefix(symbol) + daily._filename(symbol, DAY)


def _listed(symbol, data):
    prefix = _prefix(symbol)
    entries, _ = daily._xml(data, prefix, "")
    if not entries:
        return None
    if len(entries) != 2:
        raise ValueError("unpaired daily ZIP or unexpected object for " + symbol)
    sizes = []
    for entry, suffix, limit in zip(
        entries, ("", ".CHECKSUM"), (daily.MAX_ZIP, 512), strict=True
    ):
        if (
            len(entry.findall("{*}Key")) != 1
            or len(entry.findall("{*}Size")) != 1
            or entry.findtext("{*}Key") != prefix + suffix
        ):
            raise ValueError("foreign daily object for " + symbol)
        size = int(entry.findtext("{*}Size") or "0")
        if not 0 < size <= limit:
            raise ValueError("invalid daily size")
        sizes.append(size)
    return symbol, DAY, *sizes


def _catalog(folder, names, prior, *, payload=None):
    path = raw._safe(folder / "catalogs.json")
    if payload is None:
        payload = raw._read_json(path)["listings"]
    if set(payload) != set(names):
        raise ValueError("wrong number or names of listings")
    items = []
    for symbol in names:
        source = payload[symbol]
        xml = source["xml"].encode()
        if len(xml) > daily.MAX_XML or raw._digest(xml) != source["sha256"]:
            raise ValueError("listing hash mismatch for " + symbol)
        item = _listed(symbol, xml)
        if item is not None:
            items.append(item)
    active = {t[0] for t in items}
    expected = {s for s, day, _, _ in prior if day == ext.DATES[-1]} | {ACTIVE}
    missing = sorted(expected - active)
    record = {
        "date": DAY,
        "stub_sha256": STUB_SHA,
        "names": list(names),
        "listings": payload,
    }
    data = daily._pack(record)
    if len(data) > 4_000_000:
        raise ValueError("oversized exact-prefix catalog")
    summary = {
        "date": DAY,
        "stub_sha256": STUB_SHA,
        "symbols_indexed": len(names),
        "fixed_only": sorted(set(names) - active),
        "daily_only": [],
        "catalog_sha256": raw._digest(data),
    }
    return items, summary, missing, record


def _frozen(folder, names, prior):
    targets, summary, missing, record = _catalog(folder, names, prior)
    if missing:
        raise ValueError("unfinished daily catalog")
    daily._pin(folder / "catalogs.json", record, None)
    return targets, summary


def _status(items, summary):
    return {
        "ready": True,
        "day": DAY,
        "symbols": summary["symbols_indexed"],
        "archives": len(items),
        "archive_bytes": sum(z + c for _, _, z, c in items),
        "catalog_sha256": summary["catalog_sha256"],
    }


def _incomplete(folder, job, names, payload, missing):
    report = {
        "ready": False,
        "day": DAY,
        "checked": len(payload),
        "missing": missing,
        "unchecked": len(names) - len(payload),
        "stub_sha256": STUB_SHA,
    }
    data = {**report, "listings": payload}
    name = "incomplete-" + raw._digest(daily._pack(data))[:20] + ".json"
    digest = daily._pin(folder / name, data, job)
    return {**report, "diagnostic": name, "diagnostic_sha256": digest}


def plan(root: Path, workers=6):
    """Do not seal an incomplete release or mix successive catalog captures."""
    if not 1 <= workers <= 8:
        raise ValueError("use 1 to 8 workers")
    names, prior, _, _ = previous(root)
    folder = daily._base(root / "finish12")
    path = raw._safe(folder / "catalogs.json")
    if path.exists():
        return _status(*_frozen(folder, names, prior))
    folder.mkdir(exist_ok=True)
    job = daily._Job(folder)

    def request(symbol):
        xml = job.request(
            raw.BUCKET + "?prefix=" + quote(_prefix(symbol)), daily.MAX_XML
        )
        return False, {"xml": xml.decode(), "sha256": raw._digest(xml)}

    _, btc = request(ACTIVE)
    if _listed(ACTIVE, btc["xml"].encode()) is None:
        return _incomplete(folder, job, names, {ACTIVE: btc}, [ACTIVE])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        payload = job.run(
            pool, "catalog", tuple(s for s in names if s != ACTIVE), request
        )
    payload[ACTIVE] = btc
    targets, summary, missing, record = _catalog(folder, names, prior, payload=payload)
    if missing:
        return _incomplete(folder, job, names, payload, missing)
    daily._pin(path, record, job)
    return _status(targets, summary)


def collect(root: Path, workers=6):
    if not 1 <= workers <= 8:
        raise ValueError("use 1 to 8 workers")
    names, prior, _, _ = previous(root)
    folder = daily._base(root / "finish12")
    targets, summary = _frozen(folder, names, prior)
    dest = raw._safe(folder / "daily")
    dest.mkdir(exist_ok=True)
    job = daily._Job(folder)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = daily._fetch_files(job, pool, dest, targets, summary, dates=(DAY,))
    _, digest = daily._download(dest, targets, summary)
    return {**result, "download_sha256": digest}


def _fill(x, col, slots, values):
    begin = int(np.searchsorted(slots, ext.END_SLOT))
    end = int(np.searchsorted(slots, STOP))
    x[slots[begin:end] - OFFSET, col] = values[begin:end]
    return end - begin


def _assemble(root):
    names, prior, old_pins, stub = previous(root)
    folder = daily._base(root / "finish12")
    targets, summary = _frozen(folder, names, prior)
    dest = raw._safe(folder / "daily")
    pins, download = daily._download(dest, targets, summary)
    expected = {name + suffix for name in pins for suffix in ("", ".CHECKSUM")}
    if {p.name for p in dest.iterdir()} != {DAY, "download.json"} or {
        p.name for p in raw._safe(dest / DAY).iterdir()
    } != expected:
        raise ValueError("unexpected daily inventory")

    old_ids, baseline, source = ext.matrix(
        root, names, root / "stub10" / "daily", prior, old_pins
    )
    if source != stub["source"] or not np.isnan(baseline[CUT:]).all():
        raise ValueError("six-day source changed or tail not sealed")
    old_marks = mark_data(root / "stub10" / "study", NUMBER)
    np.testing.assert_array_equal(old_marks["ids"], old_ids)
    np.testing.assert_array_equal(old_marks["marks"], baseline[WEEK : 2 * WEEK, :, 3])

    current = {t[0]: t for t in targets}
    old = {t[0]: t for t in prior if t[1] == ext.DATES[-1]}
    active = set(current).union(names[j] for j in old_ids)
    ids = np.array([j for j, name in enumerate(names) if name in active], np.int32)
    position = {names[k]: j for j, k in enumerate(ids)}
    # All additional symbols are from the frozen global dictionary. Their
    # pre-existing history stays missing if they had no old archive.
    if np.array_equal(ids, old_ids):
        x = baseline[: 2 * WEEK]
    else:
        x = np.full((2 * WEEK, len(ids), 9), np.nan)
        for j, k in enumerate(old_ids):
            x[:CUT, position[names[k]]] = baseline[:CUT, j]
    if not np.isnan(x[CUT:]).all():
        raise ValueError("unexpected observations after stub cutoff")

    used26 = used27 = excluded = 0
    for symbol, col in position.items():
        terminal = []
        if symbol in old:
            slots, values, terminal = daily._decode(
                root / "stub10" / "daily",
                [old[symbol]],
                old_pins,
                calendar=ext.CALENDAR,
            )
            # Verify all nine fields and every missing slot of the shared day.
            overlap = np.full((ext.END_SLOT - 25 * 288, 9), np.nan)
            take = slots < ext.END_SLOT
            overlap[slots[take] - 25 * 288] = values[take]
            np.testing.assert_array_equal(x[25 * 288 - OFFSET : CUT, col], overlap)
            used26 += _fill(x, col, slots, values)
        if symbol in current:
            slots, values, _ = daily._decode(
                dest, [current[symbol]], pins, calendar=CALENDAR
            )
            if UTC_SPLIT - 1 in terminal and slots[0] == UTC_SPLIT:
                raise ValueError("short close without a following gap")
            used = _fill(x, col, slots, values)
            used27 += used
            excluded += len(slots) - used
    if used26 == 0 or used27 == 0:
        raise ValueError("no observed rows in part of final day")
    for j, k in enumerate(old_ids):
        np.testing.assert_array_equal(
            x[WEEK:CUT, position[names[k]], 3], old_marks["marks"][: ext.LENGTH_D, j]
        )
    matrix_hash = hashlib.sha256()
    matrix_hash.update(ids.tobytes())
    matrix_hash.update(memoryview(x).cast("B"))
    report = {
        "week": NUMBER,
        "from_msk": stamp(NUMBER, 0),
        "until_msk_exclusive": stamp(NUMBER, WEEK),
        "added_from_msk": stamp(NUMBER, ext.LENGTH_D),
        "tick_count": WEEK,
        "stub_sha256": STUB_SHA,
        "catalog_sha256": summary["catalog_sha256"],
        "download_sha256": download,
        "symbols": len(names),
        "archives": len(targets),
        "mark_columns": len(ids),
        "rows_26_utc": used26,
        "rows_27_utc": used27,
        "excluded_after_cutoff": excluded,
        "missing_added_rows": (WEEK - ext.LENGTH_D) * len(ids) - used26 - used27,
        "matrix_sha256": matrix_hash.hexdigest(),
    }
    return ids, x, report


def matrix(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return chronological global IDs and the closed 5m grid for weeks 102–103."""
    ids, x, _ = _assemble(root)
    return ids, x


def build(root: Path, *, verify_only=False):
    ids, x, report = _assemble(root)
    folder = daily._base(root / "finish12")
    study = raw._safe(folder / "study")
    path = raw._safe(raw._safe(study / "mark") / weekfile(NUMBER))
    audit = raw._safe(folder / "audit.json")
    if not verify_only and not path.exists() and not audit.exists():
        daily._space(folder, daily._size(folder), WEEK * len(ids) * 8 + 100_000)
        safe_npz(path, ids=ids, marks=x[WEEK:, :, 3], week=NUMBER)
    restored = mark_data(study, NUMBER)
    if set(restored) != {"ids", "marks", "week"}:
        raise ValueError("unexpected output fields")
    np.testing.assert_array_equal(restored["ids"], ids)
    np.testing.assert_array_equal(restored["marks"], x[WEEK:, :, 3])
    report["mark_sha256"] = _sha(path)
    if not verify_only and not audit.exists():
        daily._store(folder, daily._size(folder), audit, daily._pack(report))
    return {**report, "audit_sha256": daily._pin(audit, report, None)}


def verify(root: Path):
    return build(root, verify_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("plan", "collect", "build", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = daily._base(args.root)
    if args.action in ("plan", "collect"):
        result = (plan if args.action == "plan" else collect)(root, args.workers)
    else:
        result = (build if args.action == "build" else verify)(root)
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)
    return 0 if result.get("ready", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())

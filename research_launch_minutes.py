"""Reconcile selected Binance spot 5m archives against independent daily 1m ZIPs.

python research_launch_minutes.py RAW CACHE --start 2024-09 --end 2025-12 [--fetch]

Both months inclusive. CACHE is a dedicated flat directory reusable across ranges.
Only --fetch permits public S3 requests. Stdout is a single deterministic JSON
report. Indices refer to 5m slots from the UTC month boundary, starting at zero.
The sample covers all UTC dates with terminal, repeated or excluded partial rows,
plus two archives per month (BTC if eligible, then lowest SHA256(symbol + month)).
Control dates are the observed dates nearest the 15th, earlier on ties.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import research_crossspot_data as spot
import research_launch_data as launch

MAX_CACHE = 90_000_000
MAX_DAYS = 512
DAY_ZIP = 500_000
DAY_CSV = 1_000_000
UNIT = 100_000_000
NUMBER = re.compile(rb"[0-9]{1,20}(?:\.[0-9]{1,8})?")
CACHE_NAME = re.compile(
    r"[^\W_]+USDT-1m-[0-9]{4}-[0-9]{2}-[0-9]{2}\.zip(?:\.CHECKSUM)?"
)
Row = tuple[int, ...]
PARTIAL_DAY = ("VELODROMEUSDT", "2026-11-03")
PARTIAL_SLOT = 613
# Pin the two 1m records joined by LF. Even offsetting edits to their trade
# counts could otherwise produce an identical 5m aggregate.
PARTIAL_MINUTES = "bf336f7a97b632244776125e04577b09c06d92d6ae676932a51c4ad49e2e195d"


@dataclass
class Day:
    symbol: str
    date: str
    sha256: str
    bars: dict[int, Row]
    terminal: list[int]
    duplicates: list[int]
    partial: list[int]


def _root(path: Path) -> Path:
    if path.drive.startswith("\\\\"):
        raise ValueError("expected local directories")
    for part in (*path.absolute().parents, path.absolute()):
        launch._safe(part)
    return path.resolve()


def _cache_size(cache: Path) -> int:
    total = 0
    if cache.exists():
        for path in cache.iterdir():
            if (
                not CACHE_NAME.fullmatch(path.name)
                or not launch._safe(path).is_file()
                or path.stat().st_nlink != 1
            ):
                raise ValueError("expected a dedicated 1m cache")
            total += path.stat().st_size
            if total > MAX_CACHE:
                raise ValueError("cache limit exceeded")
    return total


def _units(value: bytes) -> int:
    """Compare exact decimal amounts, including a single 1e-8 quote unit."""
    if not NUMBER.fullmatch(value):
        raise ValueError("invalid decimal")
    whole, _, fraction = value.partition(b".")
    return int(whole + fraction.ljust(8, b"0"))


def _row(parts: list[bytes]) -> Row:
    op, hi, lo, close, qty, paid, buy, taker = (
        _units(parts[j]) for j in (1, 2, 3, 4, 5, 7, 9, 10)
    )
    trades = int(parts[8])
    if (
        not 0 < lo <= min(op, close) <= max(op, close) <= hi
        or trades >= 2**53
        or (trades == 0) != (qty == 0)
        or (trades == 0 and lo != hi)
        or buy > qty
        or taker > paid
        or _units(parts[11]) != 0
    ):
        raise ValueError("invalid OHLC, trades or volume")
    # Each fill may round its quote amount by one unit.
    for volume, quote_volume in ((qty, paid), (buy, taker), (qty - buy, paid - taker)):
        if (volume == 0) != (quote_volume == 0) or not (
            lo * volume - trades * UNIT
            <= quote_volume * UNIT
            <= hi * volume + trades * UNIT
        ):
            raise ValueError("inconsistent quote volume")
    return op, hi, lo, close, qty, paid, trades, buy, taker


def _table(
    lines: list[bytes],
    date: str,
    width: int,
    terminal: list[int],
    *,
    partial_symbol: str | None = None,
):
    """Parse independently of the pandas 5m decoder, keeping exact units."""
    month, day = date[:7], int(date[-2:]) - 1
    digits = 13 if month < "2025-01" else 16
    scale = 1000 if digits == 13 else 1_000_000
    start = (launch._calendar(month)[0] + 86400 * day) * scale
    span = 60 * width * scale
    seen: dict[int, Row] = {}
    short = []
    last = -1
    if not 0 < len(lines) <= 1440 // width:
        raise ValueError(f"invalid {width}m day size")
    if partial_symbol is not None and (
        (partial_symbol, date) != PARTIAL_DAY
        or terminal
        or len(lines) != {5: 38, 1: 187}[width]
    ):
        raise ValueError(f"unexpected partial {width}m day")
    for line in lines:
        if len(line) > 512 or not launch.RECORDS[digits].fullmatch(line):
            raise ValueError(f"malformed {width}m row")
        fields = line.split(b",")
        opened, closed = int(fields[0]), int(fields[6])
        slot, remainder = divmod(opened - start, span)
        if not last < slot < 1440 // width or remainder:
            raise ValueError(f"invalid {width}m day, clock or order")
        if partial_symbol is not None and slot == len(lines) - 1:
            expected = 1793675100000000 if width == 5 else 1793675160000000
            if opened != expected or closed != 1793675174476438:
                raise ValueError(f"unexpected partial {width}m time")
        elif closed != opened + span - 1:
            bar = 288 * day + slot * width // 5
            if (
                digits != 16
                or closed != opened + span - 1000
                or (slot + 1) * width % 5
                or bar not in terminal
            ):
                raise ValueError(f"unexpected {width}m close time")
            short.append(bar)
        seen[slot] = _row(fields)
        last = slot
    if partial_symbol is not None and last != len(lines) - 1:
        raise ValueError(f"incomplete partial {width}m day")
    if any((bar % 288 + 1) * 5 // width in seen for bar in short):
        raise ValueError("short close without a gap")
    return seen, short


def _selection(root, month, inventory, catalog_digest):
    names, pins = launch._catalog(root, month, inventory, catalog_digest)
    doc = launch._read_json(root / month / "verification.json")
    files = doc["files"]
    _, count = launch._calendar(month)
    if (
        not isinstance(files, dict)
        or doc["ok"] is not True
        or doc["month"] != month
        or doc["unverified_files"] != 0
        or doc["catalog_sha256"] != catalog_digest
        or doc["download_sha256"]
        != launch._digest(spot._read(root / month / "download.json", 4_000_000))
        or tuple(doc["symbols"]) != names
        or set(files) != set(names)
    ):
        raise ValueError(f"unverified or changed month {month}")
    # Early verification reports predate the terminal precision exception.
    legacy = month <= "2025-01" and all(
        "terminal_ms_close" not in f for f in files.values()
    )
    selected: dict[str, list[int]] = {}
    for symbol in names:
        info = files[symbol]
        marks = [] if legacy else info["terminal_ms_close"]
        duplicates = info.get("duplicates", [])
        partial = info.get("excluded_partial", [])
        expected_partial = symbol == PARTIAL_DAY[0] and month == PARTIAL_DAY[1][:7]
        if (
            info["name"] != launch._name(symbol, month)
            or info["sha256"] != pins[symbol]
            or any(
                not isinstance(slots, list)
                or len(slots) > count
                or any(type(k) is not int or not 0 <= k < count for k in slots)
                for slots in (marks, duplicates, partial)
            )
            or sorted(set(marks)) != marks
            or sorted(duplicates) != duplicates
            or ("excluded_partial" in info) != expected_partial
            or (expected_partial and (partial != [PARTIAL_SLOT] or marks or duplicates))
        ):
            raise ValueError(f"invalid verification entry {symbol} {month}")
        if marks or duplicates or partial:
            selected[symbol] = marks
    controls = sorted(
        set(names) - selected.keys(),
        key=lambda s: (s != "BTCUSDT", launch._digest((s + month).encode()), s),
    )[:2]
    if len(controls) != 2:
        raise ValueError(f"missing control archives in {month}")
    selected.update({s: [] for s in controls})
    for symbol, marks in sorted(selected.items()):
        yield symbol, marks, files[symbol]


def _calendar_lines(
    lines: list[bytes], month: str, duplicates: list[int]
) -> list[bytes]:
    """Independently verify each repeated CSV row against its UTC calendar slot."""
    first, count = launch._calendar(month)
    if not 0 < len(duplicates) <= count or len(lines) != count + len(duplicates):
        raise ValueError("repeats require a full 5m month")
    scale = 1000 if month < "2025-01" else 1_000_000
    ordered: list[bytes] = []
    repeated = []
    for line in lines:
        opened = int(line.partition(b",")[0])
        slot, offset = divmod(opened - first * scale, 300 * scale)
        if offset or not 0 <= slot < count or slot > len(ordered):
            raise ValueError("incomplete or unordered 5m calendar")
        if slot == len(ordered):
            ordered.append(line)
        elif line != ordered[slot]:
            raise ValueError(f"conflicting repeated 5m bar {slot}")
        else:
            repeated.append(slot)
    if len(ordered) != count or sorted(repeated) != duplicates:
        raise ValueError("changed duplicate 5m slots")
    return ordered


def _plan(root: Path, months) -> list[Day]:
    inventory, digest = launch._inventory(root)
    plan = []
    for month in months:
        for symbol, marks, info in _selection(root, month, inventory, digest):
            name = info["name"]
            path = root / month
            checksum = spot._read(path / (name + ".CHECKSUM"), 512)
            if spot._digest(name, checksum) != info["sha256"]:
                raise ValueError(f"changed 5m checksum {name}")
            raw = spot.checked_csv(
                name, spot._read(path / name, spot.MAX_ZIP), checksum
            )
            found = []
            duplicates = []
            partial = []
            indices, _ = launch._parse(
                raw, month, terminal=found, duplicates=duplicates, partial=partial
            )
            if (
                len(indices) != info["rows"]
                or found != marks
                or duplicates != info.get("duplicates", [])
                or partial != info.get("excluded_partial", [])
            ):
                raise ValueError(f"changed 5m archive {name}")
            dates = {k // 288 for k in marks + duplicates + partial}
            if not dates:
                dates.add(
                    min(set((indices // 288).tolist()), key=lambda k: (abs(k - 14), k))
                )
            if len(plan) + len(dates) > MAX_DAYS:
                raise ValueError("too many requested dates")
            lines = raw.splitlines()
            if duplicates:
                lines = _calendar_lines(lines, month, duplicates)
            for d in sorted(dates):
                date = f"{month}-{d + 1:02}"
                terminal = [k for k in marks if k // 288 == d]
                repeated = [k for k in duplicates if k // 288 == d]
                excluded = [k for k in partial if k // 288 == d]
                lo, hi = indices.searchsorted([d * 288, (d + 1) * 288])
                # The decoder omits the final partial bar from its index.
                bars, short = _table(
                    lines[lo : hi + len(excluded)],
                    date,
                    5,
                    terminal,
                    partial_symbol=symbol if excluded else None,
                )
                if short != terminal:
                    raise ValueError(f"inconsistent terminal rows in {name}")
                plan.append(
                    Day(
                        symbol, date, info["sha256"], bars, terminal, repeated, excluded
                    )
                )
    return plan


def _minutes(day: Day, cache: Path, job, used: int):
    name = f"{day.symbol}-1m-{day.date}.zip"
    url = launch.BUCKET + "/" + quote(f"data/spot/daily/klines/{day.symbol}/1m/{name}")
    pending: dict[Path, bytes] = {}

    def read(suffix, limit):
        path = launch._safe(cache / (name + suffix))
        if path.exists():
            return spot._read(path, limit)
        if job is None:
            raise ValueError(f"missing cached file {path.name}")
        pending[path] = job.request(url + suffix, limit)
        return pending[path]

    try:
        checksum = read(".CHECKSUM", 512)
        digest = spot._digest(name, checksum)
        raw = spot.checked_csv(name, read("", DAY_ZIP), checksum)
        if len(raw) > DAY_CSV:
            raise ValueError("oversized 1m CSV")
        lines = raw.splitlines()
        minutes, short = _table(
            lines,
            day.date,
            1,
            day.terminal,
            partial_symbol=day.symbol if day.partial else None,
        )
        if day.partial and launch._digest(b"\n".join(lines[-2:])) != PARTIAL_MINUTES:
            raise ValueError("changed 1m records in partial candle")
    except launch.AccessStopped:
        raise
    except launch.ERRORS as exc:
        raise ValueError(f"{name}: {exc}") from exc
    used += sum(map(len, pending.values()))
    if used > MAX_CACHE:
        raise ValueError("cache limit exceeded")
    for path, data in pending.items():
        launch._save(path, data)
    return minutes, short, digest, used


def _fold(rows: list[Row]) -> Row:
    # Idle minutes carry the previous quote. They are not trades, and cannot
    # set the opening price or extend the range of a traded five-minute bar.
    active = [row for row in rows if row[6]] or rows
    return (
        active[0][0],
        max(r[1] for r in active),
        min(r[2] for r in active),
        active[-1][3],
        *(sum(r[j] for r in rows) for j in range(4, 9)),
    )


def _compare(day: Day, minutes: dict[int, Row], short: list[int], digest: str):
    mismatches = []
    repeats = Counter(day.duplicates)
    compared = matched = absent = terminal_matched = duplicate_matched = 0
    partial_matched = 0
    for slot in range(288):
        bar = (int(day.date[-2:]) - 1) * 288 + slot
        five = day.bars.get(slot)
        partial = bar in day.partial
        rows = [minutes[k] for k in range(5 * slot, 5 * slot + 5) if k in minutes]
        if five is None and not rows:
            absent += 1
            continue
        if five is None or len(rows) != (2 if partial else 5):
            fields = ["missing_5m"] if five is None else ["missing_1m"]
        else:
            compared += int(not partial)
            values = _fold(rows)
            fields = [
                k for k, a, b in zip(spot.FIELDS, five, values, strict=True) if a != b
            ]
            if not fields:
                if partial:
                    partial_matched += 1
                    continue
                matched += 1
                terminal_matched += int(bar in day.terminal)
                duplicate_matched += repeats[bar]
                continue
        mismatches.append({"bar": bar, "fields": fields, "minutes": len(rows)})
    result = {
        "symbol": day.symbol,
        "date": day.date,
        "sha256_5m": day.sha256,
        "sha256_1m": digest,
        "terminal_ms_close": day.terminal,
        "minute_ms_close": short,
        "terminal_rows": len(day.terminal),
        "terminal_matched": terminal_matched,
        "minute_rows": len(minutes),
        "bars_compared": compared,
        "bars_matched": matched,
        "missing_both": absent,
        "mismatch_bars": len(mismatches),
        "mismatches": mismatches,
    }
    if day.duplicates:
        result.update(
            duplicates=day.duplicates,
            duplicate_rows=len(day.duplicates),
            duplicate_matched=duplicate_matched,
        )
    if day.partial:
        result.update(
            excluded_partial=day.partial,
            partial_rows=len(day.partial),
            partial_matched=partial_matched,
        )
    return result


def reconcile(raw: Path, cache: Path, start: str, end: str, *, fetch: bool = False):
    months = launch._months(start, end)
    raw, cache = _root(raw), _root(cache)
    if raw.is_relative_to(cache) or cache.is_relative_to(raw):
        raise ValueError("RAW and CACHE must be separate")
    used = _cache_size(cache)
    plan = _plan(raw, months)
    job = None
    if fetch:
        cache.mkdir(parents=True, exist_ok=True)
        launch._space(cache)
        job = launch._Fetch(cache)
    days = []
    for day in plan:
        minutes, short, digest, used = _minutes(day, cache, job, used)
        days.append(_compare(day, minutes, short, digest))
    keys = (
        "terminal_rows",
        "terminal_matched",
        "minute_rows",
        "bars_compared",
        "bars_matched",
        "missing_both",
        "mismatch_bars",
    )
    totals = {key: sum(row[key] for row in days) for key in keys}
    for kind in ("duplicate", "partial"):
        if any(f"{kind}_rows" in row for row in days):
            for key in (f"{kind}_rows", f"{kind}_matched"):
                totals[key] = sum(row.get(key, 0) for row in days)
    return {
        "ok": totals["mismatch_bars"] == 0
        and totals["terminal_rows"] == totals["terminal_matched"]
        and totals.get("duplicate_rows") == totals.get("duplicate_matched")
        and totals.get("partial_rows") == totals.get("partial_matched"),
        "start": start,
        "end": end,
        "archives_5m": len({(day.symbol, day.date[:7]) for day in plan}),
        "archives_1m": len(days),
        "control_archives": 2 * len(months),
        **totals,
        "days": days,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("raw", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = reconcile(args.raw, args.cache, args.start, args.end, fetch=args.fetch)
    except (*launch.ERRORS, KeyError, TypeError) as exc:
        result = {"ok": False, "error": str(exc)}
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return int(not result["ok"])


if __name__ == "__main__":
    raise SystemExit(main())

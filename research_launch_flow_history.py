"""Offline verified, time-contiguous OKX panels for the order-flow study.

The explicit capture command can fetch only retrospective public spot data.
No account, bot, message or order code. Consecutive panels have redundant
history checked for exact identity, with no capital or training reset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_data import WARM_COUNT, append_rows
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY, origin
from research_launch_holdout_data import _file
from research_launch_okx_capture import ENDPOINT, name, run
from research_launch_okx_fills import Grid
from research_launch_okx_source import (
    MAX_PACKED,
    PIN,
    RANGES,
    active,
    decode,
    first_tick,
)


def labels():
    return ("T7", "T8", "T9")


def calendar(series: str):
    if series == "T":
        start, stop = origin("2026-08-01"), origin("2026-09-20")
    elif series == "D":
        start, stop = origin("2026-10-20"), origin("2026-12-29")
    else:
        raise ValueError("unregistered OKX experiment")
    return start - WARM_COUNT, start, stop


def members(label: str):
    if label not in labels():
        raise ValueError("unregistered spot segment")
    return expected(label)


def expected(label: str):
    return {
        k: i for k, i in active().items() if first_tick(i, label) < RANGES[label][1]
    }


def unpack(doc: dict, section: str):
    wanted = {i.symbol for i in expected(section).values()}
    if (
        doc.get("endpoint") != ENDPOINT
        or doc.get("instruments") != PIN
        or set(doc.get("market", ())) != wanted
    ):
        raise ValueError("invalid public packet set")
    for receipt in doc["market"].values():
        if receipt["stop"] != RANGES[section][1]:
            raise ValueError("shifted history")
    return doc["market"]


def collect(root: Path, fetch: bool = False, workers: int = 4):
    for s in labels():
        source = run(_root(root, s), fetch, workers, s)
        items = unpack(source, s)
        _save(_root(root, s + ".json"), source)
        print(s, len(items), sum(x["rows"] for x in items.values()), flush=True)


@dataclass(frozen=True)
class Panel:
    start: int
    stop: int
    names: tuple[str, ...]
    grids: tuple[Grid, ...]
    raw: np.ndarray
    packets: dict


def fingerprint(a: np.ndarray):
    if a.ndim != 3 or not len(a) or a.shape[2] != 7 or not a.flags.c_contiguous:
        raise ValueError("unexpected overlap")
    return a.shape, hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def join_check(left: np.ndarray, right: np.ndarray):
    if fingerprint(left) != fingerprint(right):
        raise ValueError("changed overlapping market history")


def archived(root: Path, segment: str):
    if segment == "O":
        folder = _root(root, "public")
        receipt = _root(root, "receipts.json")
    else:
        base = _root(root, "back") if segment in ("A", "B") else root
        folder = _root(base, segment)
        receipt = _root(base, segment + ".json")
    body = _read(_file(receipt), 3000000)
    doc = json.loads(body, object_pairs_hook=_object)
    return folder, unpack(doc, segment), hashlib.sha256(body).hexdigest()


def piece(root: Path, series: str, first: int, end: int):
    _, start, stop = calendar(series)
    if not start <= first < end <= stop or (first - start) % DAY or (end - start) % DAY:
        raise ValueError("unaligned test period")
    warm = first - WARM_COUNT
    items = active()
    raw = np.full((end - warm, len(items), 7), np.nan)
    pins = {}
    cursor = warm
    for section in labels() if series == "T" else ("A", "B", "O"):
        begin, finish = RANGES[section]
        if finish <= warm or begin >= end:
            continue
        if max(begin, warm) != cursor:
            raise ValueError("disconnected time axis")
        cursor = min(end, finish)
        folder, market, digest = archived(root, section)
        pins[section] = digest
        for col, i in enumerate(items.values()):
            if i.symbol not in market or first_tick(i, section) >= end:
                continue
            path = _file(_root(folder, name(i)))
            t, x, m = decode(i, _read(path, MAX_PACKED), section)
            if m != market[i.symbol]:
                raise ValueError("modified market data")
            append_rows(raw, col, begin - warm, t, x)
    if cursor != end:
        raise ValueError("missing market dates")
    raw.setflags(write=False)
    return Panel(
        first,
        end,
        tuple(items),
        tuple(Grid.from_item(i) for i in items.values()),
        raw,
        pins,
    )


def panels(root: Path, series: str):
    _, start, stop = calendar(series)
    previous = None
    # Only one dense panel needs to be resident at a time. The overlap is
    # sealed as a digest even across a release of the previous price array.
    starts = (
        (start, origin("2026-09-01"), stop)
        if series == "T"
        else (start, origin("2026-11-17"), origin("2026-12-15"), stop)
    )
    from itertools import pairwise

    for a, b in pairwise(starts):
        p = piece(root, series, a, b)
        if previous:
            cutoff, names, h, tail = previous
            if cutoff != a or names != p.names or h != fingerprint(p.raw[:WARM_COUNT]):
                raise ValueError("market or price history changed at boundary")
            join_check(tail, p.raw[WARM_COUNT - 144 : WARM_COUNT])
        previous = (b, p.names, fingerprint(p.raw[-WARM_COUNT:]), p.raw[-144:].copy())
        yield p
        del p


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = p.parse_args()
    collect(args.cache, args.fetch, args.workers)


if __name__ == "__main__":
    main()

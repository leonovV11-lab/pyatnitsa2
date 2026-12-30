"""Matched summer calendars, explicitly requested public OKX history only.

The optional collection command never reads account or bot settings. The
portfolio reader is offline and verifies all previously collected packets.
"""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from research_crossspot_data import _read
from research_launch_adaptive_data import WARM_COUNT, append_rows
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY, origin
from research_launch_flow_history import (
    Panel,
    archived,
    expected,
    fingerprint,
    join_check,
    unpack,
)
from research_launch_flow_history import calendar as previous_calendar
from research_launch_flow_history import panels as previous_panels
from research_launch_holdout_data import _file
from research_launch_okx_capture import name, run
from research_launch_okx_fills import Grid
from research_launch_okx_source import MAX_PACKED, RANGES, active, decode, first_tick

SUMMERS = ("S22", "S23", "S24")
SERIES = (*SUMMERS, "D", "T")


def sections(key):
    if key not in SUMMERS:
        raise ValueError("bad summer period")
    return tuple(key + s for s in ("W", "A", "B"))


def calendar(key):
    if key in ("D", "T"):
        return previous_calendar(key)
    labels = sections(key)
    start = origin(f"20{key[1:]}-07-21")
    warm = start - WARM_COUNT
    stop = start + 50 * DAY
    if tuple(RANGES[k] for k in labels) != tuple(
        pairwise((warm, start, start + 31 * DAY, stop))
    ):
        raise ValueError("unexpected calendar")
    return warm, start, stop


def collect(root: Path, series: str, fetch: bool = False, workers: int = 4):
    for k in sections(series):
        path = _root(root, k)
        if not fetch and not path.is_dir():
            raise FileNotFoundError(k)
        doc = run(path, fetch, workers, k)
        items = unpack(doc, k)
        if len(items) != len(expected(k)):
            raise ValueError("coverage mismatch")
        _save(_root(root, k + ".json"), doc)
        print(k, len(items), sum(x["rows"] for x in items.values()), flush=True)


def panel(root: Path, series: str, begin: int, end: int):
    _, start, stop = calendar(series)
    if (begin, end) not in ((start, start + 31 * DAY), (start + 31 * DAY, stop)):
        raise ValueError("unexpected panel")
    warm = begin - WARM_COUNT
    names = active()
    values = np.full((end - warm, len(names), 7), np.nan)
    cursor = warm
    pins = {}
    for s in sections(series):
        a, b = RANGES[s]
        if a >= end or b <= warm:
            continue
        if max(a, warm) != cursor:
            raise ValueError("uncovered prices")
        cursor = min(b, end)
        folder, index, digest = archived(root, s)
        pins[s] = digest
        for col, i in enumerate(names.values()):
            if i.symbol not in index or first_tick(i, s) >= end:
                continue
            packed = _read(_file(_root(folder, name(i))), MAX_PACKED)
            t, z, info = decode(i, packed, s)
            if info != index[i.symbol]:
                raise ValueError("price or coverage changed")
            append_rows(values, col, a - warm, t, z)
    if cursor != end:
        raise ValueError("missing price coverage")
    values.setflags(write=False)
    return Panel(
        begin,
        end,
        tuple(names),
        tuple(Grid.from_item(i) for i in names.values()),
        values,
        pins,
    )


def panels(root: Path, series: str):
    _, start, stop = calendar(series)
    if series in ("D", "T"):
        yield from previous_panels(root, series)
        return
    mid = start + 31 * DAY
    a = panel(root, series, start, mid)
    terms = (a.names, a.grids)
    signature = fingerprint(a.raw[-WARM_COUNT:])
    tail = a.raw[-144:].copy()
    yield a
    del a
    b = panel(root, series, mid, stop)
    if signature != fingerprint(b.raw[:WARM_COUNT]) or (b.names, b.grids) != terms:
        raise ValueError("changed market at month boundary")
    join_check(tail, b.raw[WARM_COUNT - 144 : WARM_COUNT])
    yield b


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=SUMMERS)
    p.add_argument("cache", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    a = p.parse_args()
    collect(a.cache, a.series, a.fetch, a.workers)


if __name__ == "__main__":
    main()

"""Pinned public OKX data for the separate adaptive experiment.

The explicit capture operation reads only the chosen historical packet range.
Offline consumers check both compressed packets and raw page hashes. The older
calendar is biased by survival to the catalogue date.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_adaptive_trades import add_quarter, symbols
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY, origin
from research_launch_holdout_data import _file
from research_launch_okx_capture import ENDPOINT, name, run
from research_launch_okx_earlier import calendar as earlier_calendar
from research_launch_okx_earlier import load as earlier
from research_launch_okx_fills import Grid
from research_launch_okx_paths import load_history
from research_launch_okx_source import (
    MAX_PACKED,
    PIN,
    RANGES,
    START,
    STOP,
    WARM,
    active,
    decode,
    first_tick,
)

SECTIONS = {"Q": ("Q9", "Q10", "Q11", "Q12"), "U": ("U",)}
WARM_COUNT = 697 * 12
CLOCKS = ("A", "B", "O", "Q", "U")


def calendar(series: str):
    if series in ("A", "B"):
        return earlier_calendar(series)
    if series == "O":
        return WARM, START, STOP
    if series == "U":
        return STOP - WARM_COUNT, STOP, STOP + DAY
    if series == "Q":
        t = origin("2021-10-01")
        return t - WARM_COUNT, t, origin("2022-01-01")
    raise ValueError("unregistered historical period")


def members(label: str):
    if label not in SECTIONS["Q"] + SECTIONS["U"]:
        raise ValueError("unexpected historical segment")
    return {
        k: i for k, i in active().items() if first_tick(i, label) < RANGES[label][1]
    }


def all_cached(index: dict, series: str):
    if series not in SECTIONS:
        raise ValueError("expected dated public sample")
    return all(k in index for k in SECTIONS[series])


def collect(series: str, cache: Path, fetch: bool, workers: int):
    checks = {}
    for label in SECTIONS[series]:
        section = _root(cache, label)
        doc = run(section, fetch=fetch, workers=workers, section=label)
        if set(doc["market"]) != {i.symbol for i in members(label).values()}:
            raise ValueError("missing exchange archives")
        _save(_root(cache, label + ".json"), doc)
        checks[label] = len(doc["market"])
        print(
            "verified",
            label,
            checks[label],
            sum(p["rows"] for p in doc["market"].values()),
            flush=True,
        )
    return checks


def append_rows(cube, col, offset, slots, quotes):
    if (
        np.any(np.diff(slots) <= 0)
        or np.any(slots < 0)
        or quotes.shape != (len(slots), 9)
        or cube.ndim != 3
        or cube.shape[2] != 7
    ):
        raise ValueError("invalid dated rows")
    pos = slots + offset
    keep = (pos >= 0) & (pos < len(cube))
    selected = pos[keep]
    if (
        not np.isnan(cube[selected, col]).all()
        or not np.isfinite(quotes[keep, :7]).all()
    ):
        raise ValueError("duplicate or invalid history")
    cube[selected, col] = quotes[keep, :7]
    return len(selected)


def extra(series: str, cache: Path, public: Path, receipt: Path):
    warm, start, end = calendar(series)
    labels = ("O", "U") if series == "U" else SECTIONS[series]
    items = symbols(labels[-1]) if series == "Q" else members(labels[-1])
    if series == "Q" and set(items) - set(members(labels[-1])) != {"RVN"}:
        raise ValueError("unexpected delistings")
    counts = {}
    index = {}
    cube = np.full((end - warm, len(items), 7), np.nan)
    for label in labels:
        begin, stop = RANGES[label]
        root = public if label == "O" else _root(cache, label)
        p = (
            _root(receipt.parent, receipt.name)
            if label == "O"
            else _root(cache, label + ".json")
        )
        doc = json.loads(_read(_file(p), 3_000_000), object_pairs_hook=_object)
        wanted = {
            i.symbol
            for i in items.values()
            if first_tick(i, label) < stop and not (series == "Q" and i.coin == "RVN")
        }
        if (
            doc.get("endpoint") != ENDPOINT
            or doc.get("instruments") != PIN
            or set(doc["market"]) != wanted
            or stop <= warm
            or begin >= end
        ):
            raise ValueError("unexpected historical collection")
        index[label] = len(wanted)
        for col, i in enumerate(items.values()):
            rec = counts.setdefault(i.symbol, {"rows": 0, "packets": {}, "expected": 0})
            if i.symbol not in wanted:
                continue
            body = _read(_file(_root(root, name(i))), MAX_PACKED)
            slots, quotes, meta = decode(i, body, label)
            if meta != doc["market"][i.symbol]:
                raise ValueError("modified OKX packet")
            total = append_rows(cube, col, begin - warm, slots, quotes)
            expected = max(0, min(end, stop) - max(warm, first_tick(i, label)))
            if total > expected:
                raise ValueError("prelisting bucket")
            rec["rows"] += total
            rec["expected"] += expected
            rec["packets"][label] = {
                "usable": total,
                "sha256": meta["sha256"],
                "body": meta["body"],
            }
    if not all_cached(index, series):
        raise ValueError("missing historical group")
    if series == "Q":
        add_quarter(cache.parent, cube, items, counts, warm, end)
    for col, rec in enumerate(counts.values()):
        if rec["rows"] != int(np.isfinite(cube[:, col, 3]).sum()):
            raise ArithmeticError("coverage drift")
        rec["missing"] = rec["expected"] - rec["rows"]
        rec["inactive"] = int((cube[:, col, 6] == 0).sum())
    cube.setflags(write=False)
    return (
        tuple(items),
        tuple(Grid.from_item(i) for i in items.values()),
        cube,
        {
            "market": counts,
            "instruments": PIN,
            "endpoint": ENDPOINT,
            "start": stamp(start),
            "stop": stamp(end),
            "period": series,
            "inventory_after_period": series == "Q",
        },
    )


def history(series: str, primary: Path, cache: Path):
    public = _root(primary, "public")
    receipt = _root(primary, "receipts.json")
    if series == "O":
        return load_history(public, receipt)
    if series in ("A", "B"):
        return earlier(series, _root(primary, "back"), public, receipt)
    if series in SECTIONS:
        return extra(series, cache, public, receipt)
    raise ValueError("unexpected account calendar")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=tuple(SECTIONS))
    p.add_argument("cache", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = p.parse_args()
    collect(**vars(args))


if __name__ == "__main__":
    main()

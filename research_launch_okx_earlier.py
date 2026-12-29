"""Two earlier 28-day OKX periods. Same model, later instrument inventory.

python research_launch_okx_earlier.py collect HISTORY --fetch
python research_launch_okx_earlier.py replay HISTORY --primary PUBLIC --receipt RECEIPT --out OUT
Earlier results have survivorship bias. Consumer code must not identify
them as a new holdout or combine them into the primary account.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_day_source import DAY
from research_launch_holdout_data import _file
from research_launch_okx_capture import ENDPOINT, name, run
from research_launch_okx_fills import Grid
from research_launch_okx_source import (
    MAX_PACKED,
    PIN,
    RANGES,
    START,
    active,
    decode,
    first_tick,
)
from research_launch_okx_study import export, replay


def calendar(label: str):
    if label not in ("A", "B"):
        raise ValueError("earlier series required")
    warm = RANGES[label][0]
    start = warm + 697 * 12
    end = start + 28 * DAY
    if end > START:
        raise ArithmeticError("overlap with primary decisions")
    return warm, start, end


def insert(z: np.ndarray, col: int, offset: int, slots: np.ndarray, quotes: np.ndarray):
    pos = slots + offset
    if (
        offset < 0
        or np.any(slots < 0)
        or np.any(np.diff(slots) <= 0)
        or len(slots) != len(quotes)
    ):
        raise ValueError("unordered candle positions")
    use = pos < len(z)
    if not np.isnan(z[pos[use], col]).all():
        raise ValueError("reused history")
    z[pos[use], col] = quotes[use, :7]
    return int(use.sum())


def collect(root: Path, fetch: bool = False, workers: int = 4):
    for section in ("A", "B"):
        target = _root(root, section)
        info = run(target, fetch, workers, section)
        _save(_root(root, section + ".json"), info)
        print(
            section,
            len(info["market"]),
            sum(m["rows"] for m in info["market"].values()),
            flush=True,
        )


def load(label: str, earlier: Path, primary: Path, receipt: Path):
    warm, start, end = calendar(label)
    items = active()
    raw = np.full((end - warm, len(items), 7), np.nan)
    market = {}
    for head in ("A", "B", "O") if label == "A" else ("B", "O"):
        begin, stop = RANGES[head]
        if begin >= end or stop <= warm:
            raise ValueError("disjoint input")
        index = (
            _root(receipt.parent, receipt.name)
            if head == "O"
            else _root(earlier, head + ".json")
        )
        doc = json.loads(_read(_file(index), 3_000_000), object_pairs_hook=_object)
        root = primary if head == "O" else _root(earlier, head)
        wanted = {i.symbol for i in items.values() if first_tick(i, head) < stop}
        if (
            doc.get("endpoint") != ENDPOINT
            or doc.get("instruments") != PIN
            or set(doc.get("market", {})) != wanted
        ):
            raise ValueError("unexpected OKX history receipt")
        for col, i in enumerate(items.values()):
            q = market.setdefault(
                i.symbol,
                {
                    "symbol": i.symbol,
                    "rows": 0,
                    "pages": [],
                    "missing": 0,
                    "inactive": 0,
                    "packets": {},
                },
            )
            if i.symbol not in wanted:
                continue
            first = first_tick(i, head)
            packed = _read(_file(_root(root, name(i))), MAX_PACKED)
            slots, quotes, m = decode(i, packed, head)
            if m != doc["market"][i.symbol]:
                raise ValueError("packet change for " + i.symbol)
            count = insert(raw, col, begin - warm, slots, quotes)
            q["rows"] += count
            q["missing"] += max(0, min(stop, end) - first) - count
            q["inactive"] += int((quotes[:count, 6] == 0).sum())
            q["packets"][head] = {
                "sha256": m["sha256"],
                "usable": count,
                "first": first,
                "stop": min(stop, end),
            }
            q["pages"].extend(m["pages"])
    if sum(q["rows"] for q in market.values()) != int(np.isfinite(raw[:, :, 3]).sum()):
        raise ArithmeticError("repeated historical rows")
    raw.setflags(write=False)
    return (
        tuple(items),
        tuple(Grid.from_item(i) for i in items.values()),
        raw,
        {
            "market": market,
            "endpoint": ENDPOINT,
            "instruments": PIN,
            "period": label,
            "start": stamp(start),
            "stop": stamp(end),
        },
    )


def study(label: str, earlier: Path, primary: Path, receipt: Path, out: Path):
    names, grids, raw, ledger = load(label, earlier, primary, receipt)
    _, start, end = calendar(label)
    result = replay(
        names,
        grids,
        raw,
        start=start,
        progress=lambda t: print(label, stamp(t), flush=True),
    )
    if result.stop != end:
        raise ValueError("truncated time series")
    return export(_root(out, label), result, ledger)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    col = cmd.add_parser("collect")
    col.add_argument("folder", type=Path)
    col.add_argument("--fetch", action="store_true")
    col.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    play = cmd.add_parser("replay")
    play.add_argument("folder", type=Path)
    play.add_argument("--primary", type=Path, required=True)
    play.add_argument("--receipt", type=Path, required=True)
    play.add_argument("--out", type=Path, required=True)
    play.add_argument("--series", choices=("A", "B", "both"), default="both")
    a = p.parse_args()
    if a.action == "collect":
        collect(a.folder, a.fetch, a.workers)
    else:
        for label in ("A", "B") if a.series == "both" else [a.series]:
            doc = study(label, a.folder, a.primary, a.receipt, a.out)
            for k, r in doc["accounts"].items():
                print(label, k, r["bought"], r["final"], r["hit"], flush=True)


if __name__ == "__main__":
    main()

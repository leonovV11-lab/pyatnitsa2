"""Read just the two fixed OKX execution windows per opportunity in primary O.

Offline by default. --fetch only permits unsigned public OKX requests, for
symbol/decision pairs already recorded in one of the two registered books.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import time
from pathlib import Path

import numpy as np

from research_crossspot_data import _object, _read
from research_launch_day_book import stamp
from research_launch_day_input import _root, _save
from research_launch_holdout_data import _file
from research_launch_okx_capture import ENDPOINT, Reader
from research_launch_okx_fills import HORIZON
from research_launch_okx_source import (
    MAX_BODY,
    START,
    STOP,
    TICK_MS,
    Instrument,
    active,
    parse_candles,
    sha,
)

MINUTE = 60_000
BOOKS = ("analog", "forced")


def windows(src: Path):
    info = json.loads(
        _read(_file(_root(src, "summary.json")), 200_000), object_pairs_hook=_object
    )
    data = _read(_file(_root(src, "orders.csv")), 2_000_000)
    if (
        info["first"] != stamp(START)
        or info["stop"] != stamp(STOP)
        or info["venue"] != "OKX spot"
        or sha(data) != info["sha256"]["orders.csv"]
    ):
        raise ValueError("different primary decisions")
    items = active()
    seen = set()
    counts: dict[tuple[str, int], int] = {}
    jobs: set[tuple[int, str]] = set()
    for r in csv.DictReader(io.StringIO(data.decode())):
        key = r["policy"]
        if key not in BOOKS:
            continue
        t = int(r["tick"])
        symbol = r["symbol"]
        asset = symbol.removesuffix("-USDT")
        member = (key, t, asset)
        counts[key, t] = counts.get((key, t), 0) + 1
        if (
            asset not in items
            or items[asset].symbol != symbol
            or member in seen
            or counts[key, t] > 9
        ):
            raise ValueError("unexpected or repeated instruction")
        request_for(items[asset], t, 10)
        seen.add(member)
        jobs.add((t, asset))
    return sorted(jobs)


def close_tick(t: int, n: int):
    if n not in (10, 30) or not START <= t <= STOP - HORIZON or (t - START) % HORIZON:
        raise ValueError("not a registered execution window")
    return t + (2 if n == 10 else HORIZON)


def request_for(i: Instrument, t: int, n: int):
    end = close_tick(t, n)
    if t < i.first:
        raise ValueError("prelisting execution")
    return {
        "instId": i.symbol,
        "after": str(end * TICK_MS),
        "limit": str(n),
        "bar": "1m",
    }


def unroll(body: bytes, before: int, n: int):
    end = before * 5
    ids, z = parse_candles(body, end, MINUTE)
    if n not in (10, 30) or not np.array_equal(
        ids, np.arange(end - 1, end - n - 1, -1)
    ):
        raise ValueError("missing or incorrect execution minutes")
    return z[::-1, :7].copy()


class MinuteReader(Reader):
    def __init__(self):
        super().__init__("O")

    def _wait(self):
        # Plenty of margin even alongside one earlier-period capture.
        time.sleep(0.85)
        super()._wait()

    def read_minute(self, i: Instrument, t: int, n: int):
        return self._read_public(i, request_for(i, t, n))


def filename(i: Instrument, t: int, n: int):
    if not i.coin.isascii() or not i.coin.isalnum():
        raise ValueError("bad exchange instrument")
    close_tick(t, n)
    return f"1m-{i.symbol}-{t}-{n}.json"


def receive(p: Path, i: Instrument, t: int, n: int, reader: MinuteReader | None):
    params = request_for(i, t, n)
    endpoint = close_tick(t, n)
    path = _file(_root(p, filename(i, t, n)))
    if not path.exists():
        if reader is None:
            raise FileNotFoundError(path.name)
        if shutil.disk_usage(p).free < 600_000_000:
            raise OSError("disk reserve reached")
        body = reader.read_minute(i, t, n)
        unroll(body, endpoint, n)
        with path.open("xb") as f:
            f.write(body)
        if _read(path, MAX_BODY) != body:
            raise OSError("stored minute page mismatch")
    data = _read(path, MAX_BODY)
    unroll(data, endpoint, n)
    return {"page": path.name, "sha256": sha(data), "params": params, "tick": t}


def close_index(p: Path, receipts: list[dict]):
    known = active()
    seen = set()
    for r in receipts:
        k = r["params"]["instId"].removesuffix("-USDT")
        n = int(r["params"]["limit"])
        t = r["tick"]
        if k not in known or (t, k, n) in seen or r != receive(p, known[k], t, n, None):
            raise ValueError("changed minute page or duplicate")
        seen.add((t, k, n))
    return {"endpoint": ENDPOINT, "pages": receipts}


def capture(src: Path, p: Path, receipt: Path, fetch: bool = False):
    jobs = windows(src)
    reader = MinuteReader() if fetch else None
    items = active()
    _root(p.parent, p.name)
    if fetch:
        p.mkdir(exist_ok=True, parents=True)
    receipts = []
    for j, (t, k) in enumerate(jobs, 1):
        for n in (10, 30):
            receipts.append(receive(p, items[k], t, n, reader))
        if j % 25 == 0:
            print("windows", j, len(jobs), flush=True)
    info = close_index(p, receipts)
    _save(_file(_root(receipt.parent, receipt.name)), info)
    print(
        "completed",
        len(jobs),
        len(receipts),
        sum(int(r["params"]["limit"]) for r in receipts),
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("results", "cache", "receipt"):
        a.add_argument(k, type=Path)
    a.add_argument("--fetch", action="store_true")
    args = a.parse_args()
    capture(args.results, args.cache, args.receipt, args.fetch)


if __name__ == "__main__":
    main()

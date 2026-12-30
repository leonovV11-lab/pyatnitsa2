"""Capture or verify 5m public OKX SPOT history. No account or trading APIs.

python research_launch_okx_capture.py CACHE --fetch
python research_launch_okx_capture.py CACHE --receipt source.json

Only --fetch enables public requests. The exchange does not sign these
responses. Page hashes document this particular retrieval.
"""

from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from research_crossspot_data import _read
from research_launch_day_input import _root
from research_launch_holdout_data import _file
from research_launch_okx_source import (
    MAX_BODY,
    MAX_PACKED,
    MAX_PAGES,
    PIN,
    RANGES,
    TICK_MS,
    Instrument,
    active,
    decode,
    first_tick,
    known_end,
    page,
    prepare,
)

ENDPOINT = "https://www.okx.com/api/v5/market/history-candles"


def name(i: Instrument):
    if not i.coin.isascii() or not i.coin.isalnum():
        raise ValueError("bad instrument")
    return "5m-" + i.symbol + ".gz"


def parameters(i: Instrument, before: int, section: str = "O"):
    if not first_tick(i, section) < before <= RANGES[section][1]:
        raise ValueError("out of range")
    return {
        "instId": i.symbol,
        "bar": "5m",
        "limit": "300",
        "after": str(before * TICK_MS),
    }


class Reader:
    """Use a shared conservative rate limit and one session per worker."""

    def __init__(self, section: str = "O"):
        if section not in RANGES:
            raise ValueError("unregistered OKX request")
        self.section = section
        self.lock = threading.Lock()
        self.next = 0.0
        self.local = threading.local()
        self.stop = threading.Event()
        self.attempts = 0
        self.pairs = active()

    def _wait(self):
        while True:
            with self.lock:
                delay = self.next - time.monotonic()
                if self.stop.is_set() or self.attempts >= 17500:
                    raise RuntimeError("OKX history reader stopped")
                if delay <= 0:
                    self.next = time.monotonic() + 0.16
                    self.attempts += 1
                    return
            self.stop.wait(delay)

    def read(self, i: Instrument, before: int):
        return self._read_public(i, parameters(i, before, self.section))

    def _read_public(self, i: Instrument, params: dict[str, str]) -> bytes:
        if (
            self.pairs.get(i.coin) != i
            or set(params) != {"instId", "after", "bar", "limit"}
            or params.get("instId") != i.symbol
            or params.get("bar") not in ("1m", "5m")
            or not params["after"].isdigit()
            or not params["limit"].isdigit()
            or not 1 <= int(params["limit"]) <= 300
            or not first_tick(i, self.section) * TICK_MS
            < int(params["after"])
            <= RANGES[self.section][1] * TICK_MS
        ):
            raise ValueError("not in historical universe")
        if not hasattr(self.local, "client"):
            client = requests.Session()
            client.trust_env = False
            client.headers.update(
                {
                    "User-Agent": "Pyatnitsa2-Public-Research/1.0",
                    "Accept": "application/json",
                }
            )
            self.local.client = client
        for attempt in range(6):
            self._wait()
            try:
                self.local.client.cookies.clear()
                with self.local.client.get(
                    ENDPOINT,
                    params=params,
                    timeout=(8, 22),
                    stream=True,
                    allow_redirects=False,
                ) as resp:
                    if resp.status_code in (403, 418) or 300 <= resp.status_code < 400:
                        self.stop.set()
                        raise RuntimeError("public archive access denied")
                    if resp.status_code in (429, 503):
                        hint = resp.headers.get("Retry-After", "")
                        delay = max(30, int(hint)) if hint.isdigit() else 60
                    else:
                        resp.raise_for_status()
                        data = bytearray()
                        for block in resp.iter_content(4096):
                            data.extend(block)
                            if len(data) > MAX_BODY:
                                raise ValueError("response too large")
                        doc = json.loads(data)
                        if doc.get("code") not in ("50011", "50040"):
                            return bytes(data)
                        delay = 30
                    with self.lock:
                        self.next = max(self.next, time.monotonic() + delay)
            except (
                requests.Timeout,
                requests.ConnectionError,
                requests.HTTPError,
                requests.exceptions.ChunkedEncodingError,
            ):
                if attempt == 5:
                    raise
                self.stop.wait(2**attempt)
        raise RuntimeError("public request limit reached")


def capture(root: Path, i: Instrument, reader: Reader | None, section: str = "O"):
    first = first_tick(i, section)
    if first >= RANGES[section][1]:
        raise ValueError("not listed")
    path = _file(_root(root, name(i)))
    if path.exists():
        try:
            return decode(i, _read(path, MAX_PACKED), section)[2]
        except zlib.error as exc:
            raise ValueError("damaged historical packet") from exc
    if reader is None:
        raise FileNotFoundError(path.name)
    if shutil.disk_usage(root).free < 600_000_000:
        raise OSError("disk reserve reached")
    pages = []
    before = RANGES[section][1]
    for _ in range(MAX_PAGES):
        if before <= first:
            break
        response = reader.read(i, before)
        if pages and known_end(i, section, before, response):
            pages.append(response)
            break
        ids, _, _ = page(i, response, before)
        before = int(ids[-1])
        pages.append(response)
    data = prepare(i, pages)
    receipt = decode(i, data, section)[2]
    with path.open("xb") as f:
        f.write(data)
    if _read(path, MAX_PACKED) != data:
        raise OSError("stored packet mismatch")
    return receipt


def run(root: Path, fetch: bool = False, workers: int = 4, section: str = "O"):
    if not 1 <= workers <= 6:
        raise ValueError("invalid worker count")
    _root(root.parent, root.name)
    if fetch:
        root.mkdir(exist_ok=True, parents=True)
    reader = Reader(section) if fetch else None
    report = {}
    failures = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {
            pool.submit(capture, root, i, reader, section): i
            for i in active().values()
            if first_tick(i, section) < RANGES[section][1]
        }
        for f in as_completed(futures):
            i = futures[f]
            try:
                record = f.result()
            except Exception as e:
                failures.append(i.symbol)
                print("failed", i.symbol, type(e).__name__, str(e)[:120], flush=True)
                if (
                    reader is not None
                    and not reader.stop.is_set()
                    and len(failures) < 10
                    and not isinstance(e, OSError)
                ):
                    continue
                if reader is not None:
                    reader.stop.set()
                for pending in futures:
                    pending.cancel()
                raise
            report[i.symbol] = record
            print(
                i.symbol,
                len(report),
                record["rows"],
                record["missing"],
                record["sha256"],
                flush=True,
            )
    if failures:
        raise ValueError("incomplete history for " + ",".join(failures))
    return {"instruments": PIN, "endpoint": ENDPOINT, "market": report}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--receipt", type=Path)
    args = p.parse_args()
    report = run(args.cache, args.fetch, args.workers)
    if args.receipt:
        dest = _file(_root(args.receipt.parent, args.receipt.name))
        with dest.open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, sort_keys=True, separators=(",", ":"))
    print("total", sum(m["rows"] for m in report["market"].values()))


if __name__ == "__main__":
    main()

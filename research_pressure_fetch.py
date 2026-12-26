"""Optional reproducibility step. Fetch only public, historical Bybit spot OHLCV."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
from pathlib import Path

import aiohttp

from pressure_policy import DAY
from research_pressure_data import (
    ASSETS,
    DATA_END,
    DATA_START,
    END,
    FIVE,
    MINUTE,
    page_array,
)

PUBLIC_URL = "https://api.bybit.com/v5/market/kline"
EXT_END = END + 5 * DAY


def work(root: Path, extra: bool):
    left, right = (DATA_END, EXT_END) if extra else (DATA_START, DATA_END)
    for step in (FIVE, MINUTE):
        path = root / ("extra" if extra else "") / ("raw" if step == FIVE else "minute")
        for stamp in range(left, right, step * 1000):
            stop = min(stamp + step * 1000, right)
            for symbol in ASSETS:
                yield path / symbol / f"{stamp}.json.gz", symbol, stamp, stop, step


async def download(root: Path, extra: bool) -> None:
    timeout = aiohttp.ClientTimeout(total=38)
    async with aiohttp.ClientSession(
        trust_env=False, cookie_jar=aiohttp.DummyCookieJar(), timeout=timeout
    ) as client:
        for index, (target, symbol, a, b, step) in enumerate(work(root, extra), 1):
            if target.exists():
                with gzip.open(target, "rb") as source:
                    page_array(json.load(source), symbol, a, b, step)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            params = {
                "symbol": symbol + "USDT",
                "start": a * 1000,
                "end": b * 1000 - 1,
                "interval": step // 60,
                "category": "spot",
                "limit": 1000,
            }
            for attempt in range(4):
                await asyncio.sleep(0.25 if not attempt else 5 * attempt)
                try:
                    async with client.get(
                        PUBLIC_URL, params=params, allow_redirects=False
                    ) as res:
                        if res.status not in (200, 429, 500, 502, 503, 504):
                            raise ValueError(f"HTTP {res.status} access not available")
                        res.raise_for_status()
                        payload = await res.read()
                    page_array(json.loads(payload), symbol, a, b, step)
                    break
                except (TimeoutError, aiohttp.ClientError):
                    if attempt == 3:
                        raise
            else:
                raise RuntimeError("no page")
            with target.open("xb") as output:
                output.write(gzip.compress(payload, mtime=0))
            if index % 20 == 0:
                print(index, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--extra", action="store_true", help="separate 21-26 December slice"
    )
    options = parser.parse_args()
    asyncio.run(download(options.archive, options.extra))

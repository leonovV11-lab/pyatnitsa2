"""Strict local Bybit spot archive reader. All timestamps are UTC seconds."""

from __future__ import annotations

import argparse
import gzip
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from pressure_policy import MSK, WEEK

ASSETS = (
    "BTC",
    "ETH",
    "SOL",
    "XRP",
    "DOGE",
    "ADA",
    "LINK",
    "LTC",
    "AVAX",
    "DOT",
    "BCH",
    "NEAR",
    "TRX",
    "AAVE",
    "UNI",
    "SUI",
)
DATA_START = 1750032000
DATA_END = 1797811200
END = DATA_END - MSK
START = END - 52 * WEEK
MINUTE = 60
FIVE = 300
N_BARS = (DATA_END - DATA_START) // MINUTE


def events() -> tuple[int, ...]:
    data = json.loads(
        Path(__file__).with_name("pressure_fomc.json").read_text(encoding="utf-8")
    )
    seq: list[int] = []
    for row in data:
        stamp = int(row["issued_utc"])
        date = datetime.fromtimestamp(stamp, UTC).strftime("%Y%m%d")
        prefix = "https://www.federalreserve.gov/newsevents/pressreleases/monetary"
        if row["url"] != prefix + date + "a.htm" or not re.fullmatch(
            "[a-f0-9]{64}", row["sha256"]
        ):
            raise ValueError("unexpected official statement")
        if not DATA_START <= stamp < DATA_END or seq and stamp <= seq[-1]:
            raise ValueError("event order")
        seq.append(stamp)
    return tuple(seq)


def page_array(document: dict, symbol: str, a: int, b: int, step: int) -> np.ndarray:
    if document.get("retCode") != 0 or step not in (MINUTE, FIVE):
        raise ValueError("exchange error or unsupported interval")
    result = document["result"]
    if result["category"] != "spot" or result["symbol"] != symbol + "USDT":
        raise ValueError("wrong market")
    values = np.asarray(result["list"], dtype=np.float64)[::-1]
    expected = np.arange(a, b, step, dtype=np.int64) * 1000
    if values.shape != (len(expected), 7) or not np.array_equal(values[:, 0], expected):
        raise ValueError(
            f"{symbol} missing, duplicate, reordered or misaligned candle at {a}"
        )
    _, o, h, low, c, volume, turnover = values.T
    if (
        not np.isfinite(values).all()
        or (low <= 0).any()
        or (low > np.minimum(o, c)).any()
        or (h < np.maximum(o, c)).any()
        or (volume < 0).any()
        or (turnover < 0).any()
    ):
        raise ValueError(f"{symbol} invalid OHLCV at {a}")
    return values[:, 1:]


def compare(minute: np.ndarray, five: np.ndarray) -> np.ndarray:
    if minute.shape != (5 * len(five), 6) or five.shape != (len(five), 6):
        raise ValueError("inconsistent time scales")
    split = minute.reshape(-1, 5, 6)
    grouped = np.column_stack(
        (
            split[:, 0, 0],
            split[:, :, 1].max(axis=1),
            split[:, :, 2].min(axis=1),
            split[:, -1, 3],
            split[:, :, 4:].sum(axis=1),
        )
    )
    return np.asarray(np.isclose(grouped, five, rtol=1e-9, atol=1e-9).all(axis=1))


def archive(root: Path, symbol: str, step: int, until: int = DATA_END) -> np.ndarray:
    if symbol not in ASSETS or step not in (MINUTE, FIVE):
        raise ValueError("unregistered market")
    folder = root / ("raw" if step == FIVE else "minute") / symbol
    pages = []
    for at in range(DATA_START, until, step * 1000):
        with gzip.open(folder / f"{at}.json.gz", "rb") as src:
            pages.append(
                page_array(
                    json.load(src), symbol, at, min(DATA_END, at + step * 1000), step
                )
            )
    return np.vstack(pages)[: (until - DATA_START) // step]


def digest(values: np.ndarray) -> str:
    return sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()


def convert(root: Path, out: Path, symbol: str) -> dict:
    minute = archive(root, symbol, MINUTE)
    five = archive(root, symbol, FIVE)
    agreement = compare(minute, five)
    out.mkdir(parents=True, exist_ok=True)
    stats: dict = {"symbol": symbol, "disagreements": int((~agreement).sum())}
    for scale, values in (("minute", minute), ("five", five)):
        stats[scale] = {
            "count": len(values),
            "inactive": int(np.sum((values[:, 4:] <= 0).any(axis=1))),
            "sha256": digest(values),
        }
        np.save(out / f"{symbol}-{scale}.npy", values, allow_pickle=False)
    return stats


@dataclass(frozen=True)
class Market:
    minute: np.ndarray
    five: np.ndarray
    agreement: np.ndarray


def read_market(root: Path, stats: dict) -> Market:
    symbol = stats["symbol"]
    if symbol not in ASSETS:
        raise ValueError("market not registered")

    def checked(scale: str, count: int) -> np.ndarray:
        a = np.load(root / f"{symbol}-{scale}.npy", mmap_mode="r", allow_pickle=False)
        if (
            a.shape != (count, 6)
            or not np.isfinite(a).all()
            or digest(a) != stats[scale]["sha256"]
        ):
            raise ValueError(f"{symbol} corrupt {scale} data")
        return a

    minute = checked("minute", N_BARS)
    five = checked("five", N_BARS // 5)
    agree = compare(minute, five)
    if int((~agree).sum()) != stats["disagreements"]:
        raise ValueError("bad agreement count")
    return Market(minute, five, agree)


def market_panel(root: Path) -> dict[str, Market]:
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if tuple(x["symbol"] for x in rows) != ASSETS:
        raise ValueError("incomplete or duplicated asset set")
    return {row["symbol"]: read_market(root, row) for row in rows}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("destination", type=Path)
    opts = cli.parse_args()
    rows = []
    for symbol in ASSETS:
        row = convert(opts.archive, opts.destination, symbol)
        rows.append(row)
        print(
            symbol,
            row["disagreements"],
            row["minute"]["inactive"],
            row["five"]["inactive"],
            flush=True,
        )
    (opts.destination / "manifest.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

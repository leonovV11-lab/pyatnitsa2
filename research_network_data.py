"""Weekly studies with positions held across Mondays, supply history and Bitcoin transaction fees."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from research_relay_study import digest, write
from research_spot_portfolio import midnight

DAY = 86400
WEEK = 7 * DAY
WARM = 128
DATA = {
    "development": ("binance", midnight("2019-01-07"), midnight("2022-01-03")),
    "validation": ("binance", midnight("2022-01-03"), midnight("2024-01-01")),
    "test": ("bybit", midnight("2024-01-01"), midnight("2026-12-14")),
    "replication": ("binance", midnight("2024-01-01"), midnight("2026-12-14")),
    "earlier": ("bitstamp", midnight("2013-01-07"), midnight("2018-01-01")),
}
PERIODS = ((10, 50), (20, 65), (20, 100), (40, 120))
MODES = ("full", "fee", "stable", "price", "passive")
O, C, Q = range(3)
TOTAL, USDT, USDC, FEES = range(4)


@dataclass(frozen=True)
class Tape:
    venue: str
    first: int
    hourly: np.ndarray
    external: np.ndarray

    def __post_init__(self):
        n = len(self.hourly)
        if (
            self.venue not in {"binance", "bybit", "bitstamp"}
            or type(self.first) is not int
            or (self.first - DATA["test"][1]) % WEEK
            or n <= WARM
            or (n - WARM) % 7
            or self.hourly.shape != (n, 24, len(self.symbols), 3)
            or self.external.shape != (n, 4)
            or self.hourly.dtype != np.float64
            or self.external.dtype != np.float64
            or np.isinf(self.hourly).any()
            or np.isinf(self.external).any()
            or np.any(self.hourly <= 0)
            or np.any(self.external < 0)
            or np.any(np.isfinite(self.hourly[:, :, :, C]) != np.isfinite(self.hourly[:, :, :, Q]))
            or np.any(np.isfinite(self.hourly[:, :, :, C]) & ~np.isfinite(self.hourly[:, :, :, O]))
            or (self.venue == "bitstamp" and np.isfinite(self.external[:, :3]).any())
        ):
            raise ValueError("Invalid spot history, calendar or network data")
        self.hourly.flags.writeable = False
        self.external.flags.writeable = False

    @property
    def symbols(self) -> tuple[str, ...]:
        return ("BTC",) if self.venue == "bitstamp" else ("BTC", "ETH")

    @property
    def days(self) -> int:
        return len(self.hourly) - WARM


@dataclass(frozen=True)
class Rule:
    fast: int
    slow: int
    band: int
    need: int
    exit_on_flow: bool

    def __post_init__(self):
        if (
            any(type(n) is not int for n in (self.fast, self.slow, self.band, self.need))
            or type(self.exit_on_flow) is not bool
            or (self.fast, self.slow) not in PERIODS
            or self.band not in (0, 2, 5)
            or self.need not in (1, 2, 3)
            or (self.need == 1 and self.exit_on_flow)
        ):
            raise ValueError("Unregistered network rule")


def grid():
    for (fast, slow), band, need in product(PERIODS, (0, 2, 5), (1, 2, 3)):
        for sell in (False, True) if need > 1 else (False,):
            yield Rule(fast, slow, band, need, sell)


def align(key: str, p: Tape):
    if (p.venue, p.first, p.first + p.days * DAY) != DATA[key]:
        raise ValueError("Expected the complete registered sample")


def save(root: Path, key: str, p: Tape, sources: dict):
    align(key, p)
    file = root / (key + ".npz")
    if file.exists() or file.with_suffix(".json").exists():
        raise FileExistsError("Use a new data directory")
    np.savez_compressed(file, hourly=p.hourly, external=p.external, venue=p.venue, first=p.first)
    write(file.with_suffix(".json"), {"sha": digest(file), "sources": sources})


def verify(root: Path, key: str) -> str:
    if key not in DATA:
        raise ValueError("Invalid period")
    f = root / (key + ".npz")
    code = json.loads(f.with_suffix(".json").read_bytes())["sha"]
    if digest(f) != code:
        raise ValueError("Market sample changed")
    return code


def load(root: Path, key: str) -> Tape:
    verify(root, key)
    with np.load(root / (key + ".npz"), allow_pickle=False) as z:
        if (
            set(z.files) != {"venue", "first", "hourly", "external"}
            or z["first"].shape
            or z["first"].dtype.kind != "i"
        ):
            raise ValueError("Unexpected network dataset")
        p = Tape(z["venue"].item(), int(z["first"]), z["hourly"], z["external"])
    align(key, p)
    return p


@dataclass(frozen=True)
class Signals:
    price: np.ndarray
    turnover: np.ndarray
    average: dict[int, np.ndarray]
    votes: np.ndarray
    fee: np.ndarray
    stable: np.ndarray


def observed(p: Tape) -> tuple[np.ndarray, np.ndarray]:
    """Last price and its age for each hourly close. A future price can never fill an earlier gap."""
    values = p.hourly[:, :, :, C].reshape(-1, len(p.symbols))
    stamps = np.arange(len(values))[:, None]
    last = np.maximum.accumulate(np.where(np.isfinite(values), stamps, -1), axis=0)
    prior = values[np.maximum(last, 0), np.arange(len(p.symbols))]
    return np.where(last >= 0, prior, np.nan), stamps - last


def features(p: Tape, lag: int) -> Signals:
    if lag not in (4, 8):
        raise ValueError("Incorrect publication buffer")
    index = np.arange(WARM, WARM + p.days)
    # Moscow day starts at UTC 21:00. Three hourly bars later the previous UTC day is complete.
    last, age = observed(p)
    daily = np.where(age[2::24] < 24, last[2::24], np.nan)
    price = np.where(age[2::24][index] == 0, daily[index], np.nan)
    average = {}
    for n in sorted({i for pair in PERIODS for i in pair}):
        rows = np.lib.stride_tricks.sliding_window_view(daily, n, axis=0)[index - n + 1]
        average[n] = np.mean(rows, axis=2)
    raw = p.hourly[:, :, :, Q].reshape(-1, len(p.symbols))
    previous = index[:, None] * 24 + 3 - np.arange(1, 25)[None, :]
    turnover = np.nansum(raw[previous], axis=1)
    t = index - lag
    ext = p.external
    stable = np.zeros(len(t), int)
    stable += ext[t, TOTAL] > ext[t - 14, TOTAL]
    stable += ext[t, TOTAL] > ext[t - 56, TOTAL]
    stable += (ext[t, USDT] > ext[t - 28, USDT]) & (ext[t, USDC] > ext[t - 28, USDC])
    complete = (ext[t[:, None] - np.array([0, 14, 56]), TOTAL] > 0).all(axis=1) & (
        ext[t[:, None] - np.array([0, 28]), 1:3] > 0
    ).all(axis=(1, 2))
    stable = np.where(complete, stable, -1)
    activity = ext[t[:, None] - np.arange(70), FEES]
    fee = np.where(
        np.isfinite(activity).all(axis=1),
        (activity[:, :14].mean(axis=1) > activity[:, 14:].mean(axis=1)).astype(int),
        -1,
    )
    votes = np.where((stable >= 0) & (fee >= 0), stable + fee, -1)
    return Signals(price, turnover, average, votes, fee, stable)


def changes(rule: Rule, data: Signals, mode: str) -> tuple[np.ndarray, np.ndarray]:
    if mode not in MODES:
        raise ValueError("Unknown demand condition")
    if mode == "passive":
        return np.ones_like(data.price, bool), np.zeros_like(data.price, bool)
    f = data.average[rule.fast]
    s = data.average[rule.slow]
    band = rule.band / 100.0
    ready = np.isfinite(f) & np.isfinite(s) & np.isfinite(data.price)
    enter = ready & (f > s) & (data.price > s * (1 + band))
    leave = ~ready | (f < s * (1 - band / 2)) | (data.price < s * (1 - band))
    if mode == "price":
        return enter, leave
    flag = {"full": data.votes, "fee": data.fee, "stable": data.stable}[mode][:, None]
    minimum = {"full": rule.need, "stable": 2, "fee": 1}[mode]
    enter &= flag >= minimum
    leave |= flag < 0
    if mode == "full" and rule.exit_on_flow:
        leave |= flag < minimum - 1
    return enter, leave

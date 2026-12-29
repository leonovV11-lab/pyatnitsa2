"""Signal-only rolling state for the V19 carry study. No fills or labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research_launch_day_features import EXCLUDED

HOURS = 12  # 5-minute intervals per whole hour
WINDOW = 29 * 24 + 1  # 696 hourly intervals and the price at the left edge
COUNT = 9


@dataclass(frozen=True)
class Ranking:
    tick: int
    names: tuple[str, ...]
    price: np.ndarray
    hour: np.ndarray
    day: np.ndarray
    index: np.ndarray
    week: np.ndarray
    month: np.ndarray
    vol: np.ndarray
    score: np.ndarray
    breadth: float
    btc: float
    open: bool
    targets: np.ndarray
    liquid: np.ndarray


def decide(
    tick: int,
    names: tuple[str, ...],
    closes: np.ndarray,
    paid: np.ndarray,
    active: np.ndarray,
):
    """Use prices at the last fully closed 5m boundary, never the new open."""
    n = len(names)
    if (
        not n
        or tick % HOURS
        or names != tuple(sorted(set(names)))
        or any(not s.endswith("USDT") for s in names)
        or closes.shape != (WINDOW, n)
        or paid.shape != (24, n)
        or active.shape != (n,)
        or active.dtype.kind != "b"
    ):
        raise ValueError("one complete market clock is required")
    available = np.isfinite(closes)
    anchors = available[[-1, -25, -193, -673, -697]].all(0)
    # Last 696 close timestamps plus a separate required left anchor.
    covered = available[1:].sum(0) * 100 >= 95 * (WINDOW - 1)
    daily = paid.sum(0)
    latest = paid[-1].copy()
    # Each sum is over 12 or 24 non-negative terms. Avoid false exclusions
    # at exact decimal thresholds. Even 16 ulps at 500,000 is < 1e-9.
    liquid_day = daily >= 500_000.0 - 16 * np.spacing(500_000.0)
    liquid_hour = latest >= 20_000.0 - 16 * np.spacing(20_000.0)
    eligible = anchors & covered & active & liquid_day & liquid_hour
    eligible &= np.array([s[:-4] not in EXCLUDED for s in names])
    ids = np.flatnonzero(eligible)
    price = closes[-1].copy()
    week = np.full(n, np.nan)
    month = np.full(n, np.nan)
    vol = np.full(n, np.nan)
    score = np.full(n, np.nan)
    c = closes[-169:, ids]
    if (c <= 0).any() or (closes[[-25, -193, -673, -697]][:, ids] <= 0).any():
        raise ValueError("nonpositive quote")
    week[ids] = closes[-25, ids] / closes[-193, ids] - 1
    month[ids] = closes[-25, ids] / closes[-697, ids] - 1
    # Missing adjacent observations are omitted, never spliced together.
    if len(ids):
        change = np.diff(np.log(c), axis=0)
        vol[ids] = np.nanstd(change, axis=0) * np.sqrt(24.0)
        score[ids] = 0.5 * (week[ids] + month[ids]) / (vol[ids] + 0.01)
        if not np.all(np.isfinite(score[ids] + daily[ids])):
            raise ValueError("bad strength or turnover")
    btc = float("nan")
    if "BTCUSDT" in names:
        col = names.index("BTCUSDT")
        if eligible[col]:
            btc = float(price[col] / closes[-673, col] - 1)
    return _choose(tick, names, price, latest, daily, ids, week, month, vol, score, btc)


LEGACY = frozenset(["ARB", "BB", "BNB", "CKB", "DGB", "PHB", "SHIB", "TRB", "YB"])
OMIT = frozenset(["USDSB", "U", "KGST", "PAXG", "XAUT"])


def restricted(pair: str) -> bool:
    base = pair[:-4]
    return base in OMIT or (base.endswith("B") and base not in LEGACY)


def screened(r: Ranking):
    """Independent sensitivity analysis. Keep the original scores untouched."""
    ids = np.array([j for j in r.index if not restricted(r.names[j])], dtype=int)
    return _choose(
        r.tick,
        r.names,
        r.price,
        r.hour,
        r.day,
        ids,
        r.week,
        r.month,
        r.vol,
        r.score,
        r.btc,
    )


def _choose(tick, names, price, latest, daily, ids, week, month, vol, score, btc):
    rising = int((week[ids] > 0).sum())
    breadth = rising / len(ids) if len(ids) else 0.0
    gate = len(ids) >= 3 and btc > 0 and 2 * rising >= len(ids)
    long = ids[(week[ids] > 0) & (month[ids] > 0)] if gate else ids[:0]
    leaders = long[np.argsort(-score[long], kind="stable")[:COUNT]]
    liquid = ids[np.argsort(-daily[ids], kind="stable")[:COUNT]]
    return Ranking(
        tick,
        names,
        price,
        latest,
        daily,
        ids,
        week,
        month,
        vol,
        score,
        breadth,
        btc,
        gate,
        leaders,
        liquid,
    )


class History:
    """Two mirrored ring buffers let us pass contiguous past-only windows."""

    def __init__(self, names: tuple[str, ...]):
        self.names = names
        self.n = 0
        self.next = None
        self.close = np.full((WINDOW * 2, len(names)), np.nan)
        self.paid = np.full((48, len(names)), np.nan)
        self.active = np.zeros(len(names), bool)

    def observe(self, tick: int, bar: np.ndarray):
        if (
            bar.shape != (HOURS, len(self.names), 9)
            or tick % HOURS
            or self.next not in (None, tick)
        ):
            raise ValueError("incomplete or out-of-order hour")
        col = self.n % WINDOW
        p = self.n % 24
        self.close[[col, col + WINDOW]] = bar[-1, :, 3]
        self.paid[[p, p + 24]] = bar[:, :, 5].sum(0)
        live = bar[:, :, 6] > 0
        self.active = live[-1] & (live.sum(0) >= 10)
        self.next = tick + HOURS
        self.n += 1

    def snapshot(self, tick: int):
        if self.n < WINDOW or self.next != tick:
            raise ValueError("not enough past observations at the requested hour")
        i = self.n % WINDOW
        j = self.n % 24
        return decide(
            tick,
            self.names,
            self.close[i : i + WINDOW],
            self.paid[j : j + 24],
            self.active,
        )

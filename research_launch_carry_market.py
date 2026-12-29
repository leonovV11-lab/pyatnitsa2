"""Continuous 5m clocks for independent full-budget historical replays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research_launch_carry_rank import HOURS, WINDOW
from research_launch_carry_source import (
    DAYS,
    MONTHS,
    capture,
    catalog,
    extract,
    grid,
    unpack,
)
from research_launch_day_input import _root
from research_launch_day_source import Network, index, month, origin


@dataclass(frozen=True)
class Span:
    start: int
    stop: int

    @property
    def warm(self):
        return self.start - WINDOW * HOURS

    @property
    def hours(self):
        return (self.stop - self.start) // HOURS


SAMPLES = {
    "D": Span(origin("2026-12-01"), origin("2026-12-29")),
    "Y": Span(origin("2018-01-01"), origin("2019-01-01")),
    "Z": Span(origin("2019-01-01"), origin("2020-01-01")),
    "R": Span(origin("2026-06-01"), origin("2026-12-01")),
}


def sources(key: str):
    if key not in SAMPLES:
        raise ValueError("unregistered period")
    if key in ("Y", "Z"):
        items = catalog("old")
        return {
            k: v
            for k, v in items.items()
            if (
                "2017-12" <= k <= "2018-12"
                if key == "Y"
                else "2018-12" <= k <= "2019-12"
            )
        }
    recent = index("T")
    if key == "R":
        return {k: row for k, row in recent.items() if k >= "2026-05"}
    return {"2026-11": recent["2026-11"], **catalog("dec")}


def universe(groups):
    names = tuple(
        sorted({item.symbol for entries in groups.values() for item in entries})
    )
    if not names or "BTCUSDT" not in names:
        raise ValueError("incomplete universe")
    return names


def packet_grid(root, period, items, ledger):
    tag = "old" if period in MONTHS else "dec"
    body = capture(_root(root, tag) / (period + ".bin"), items, None, 1)
    first, n = grid(period)
    g = np.full((n, len(items), 9), np.nan)
    records = {}
    for j, (item, (c, b)) in enumerate(zip(items, unpack(items, body), strict=True)):
        try:
            slots, quotes, receipt = extract(item, c, b)
        except ValueError as exc:
            raise ValueError(f"{item.name}: {exc}") from exc
        g[slots, j, :] = quotes
        records[item.symbol] = receipt
    ledger[period] = records
    return first // 300, tuple(i.symbol for i in items), g


def chunks(groups, root: Path, recent: Path | None, ledger: dict, *, online=False):
    gate = Network("T") if online else None
    for period, items in groups.items():
        if period in MONTHS or period in DAYS:
            yield packet_grid(root, period, items, ledger)
        else:
            folder = _root(recent, period) if recent is not None else None
            yield month(items, folder, gate, 3, ledger)


def stream(chunks, names: tuple[str, ...], begin: int, stop: int):
    """Emit each hour exactly once, across UTC boundaries and changes of listing.

    The global columns identify assets only. No decision uses tomorrow's
    row count, order book, listing status or survival.
    """
    if (
        begin >= stop
        or begin % HOURS
        or stop % HOURS
        or names != tuple(sorted(set(names)))
    ):
        raise ValueError("invalid chronological grid")
    lookup = {s: i for i, s in enumerate(names)}
    last = None
    wanted = begin
    for tick, syms, quotes in chunks:
        n = len(quotes)
        if (
            n == 0
            or tick % HOURS
            or n % HOURS
            or last not in (None, tick)
            or quotes.shape != (n, len(syms), 9)
            or syms != tuple(sorted(set(syms)))
            or not set(syms).issubset(lookup)
        ):
            raise ValueError("foreign, missing, duplicated or unordered bars")
        last = tick + n
        columns = [lookup[name] for name in syms]
        for t in range(max(begin, tick), min(stop, last), HOURS):
            if t != wanted:
                raise ValueError("hourly clock gap")
            frame = np.full((HOURS, len(names), 9), np.nan)
            frame[:, columns, :] = quotes[t - tick : t - tick + HOURS]
            yield t, frame
            wanted += HOURS
        del quotes
    if wanted != stop:
        raise ValueError("incomplete historical window")


def history(key: str, root: Path, recent: Path | None, ledger: dict, *, online=False):
    span = SAMPLES[key]
    groups = sources(key)
    names = universe(groups)
    bars = chunks(groups, root, recent, ledger, online=online)
    return names, stream(bars, names, span.warm, span.stop)

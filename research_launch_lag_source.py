"""V35. Fixed OKX calendars. UTC+8 archives to full trailing and target MSK days."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_book import stamp
from research_launch_day_source import origin
from research_launch_universe_data import ACTIVE, calendar, day, label, read_seal
from research_launch_universe_features import DAY, HOUR

DATES = {
    "earlier": (origin("2024-09-10"), origin("2024-10-31")),
    "later": (origin("2024-10-31"), origin("2026-12-30")),
}
SOURCES = ("extra", "past", "year", "next")
SHIFT = (8 - 3) * HOUR


def periods(series):
    require(series in DATES, "unknown series")
    return SOURCES[:1] if series == "earlier" else SOURCES


def locate(start, stop, parts):
    """Find every source once. One history day and part of the next are needed."""
    d = date.fromisoformat(stamp(start)[:10])
    n, tail = divmod(stop - start, DAY)
    require(n > 0 and not tail and origin(d.isoformat()) == start, "invalid interval")
    index = {}
    for key in parts:
        for s in calendar(key):
            require(s not in index, "inventory overlap")
            index[s] = key
    labels = [(d + timedelta(days=k)).isoformat() for k in range(-1, n + 1)]
    require(all(tag in index for tag in labels), "missing archive")
    return [(index[tag], tag) for tag in labels]


def windows(start, stop, names, parts, load):
    """Align the union by identifier. No backfilling across listings or delistings."""
    index = {name: j for j, name in enumerate(names)}
    require(len(index) == len(names) > 0, "bad market")

    def frame(pair):
        syms, z = load(*pair)
        require(
            z.shape == (DAY, len(syms), 6) and len(set(syms)) == len(syms),
            "invalid data",
        )
        keep = [(i, index[s]) for i, s in enumerate(syms) if s in index]
        out = np.full((DAY, len(names), 6), np.nan)
        if keep:
            src, dst = zip(*keep)
            out[:, dst, :] = z[:, src, :]
        return out

    tags = locate(start, stop, parts)
    last = frame(tags[0])
    current = frame(tags[1])
    for j, pair in enumerate(tags[2:]):
        following = frame(pair)
        yield (
            start + j * DAY,
            np.concatenate((last[SHIFT:], current, following[:SHIFT])),
        )
        last, current = current, following


def inputs(series, sources):
    parts = periods(series)
    return history(parts, sources, *DATES[series])


def history(parts, sources, start, stop):
    require(set(sources) == set(parts), "missing or excess inputs")
    docs = {}
    union = set()
    for part in parts:
        folder, pin = sources[part]
        doc = read_seal(folder, pin, part)
        require(doc.get("aggregation") == ACTIVE, "expected active bars")
        union.update(doc["active"])
        docs[part] = doc
    names = tuple(sorted(union))

    def load(part, tag):
        key = label(tag, part)
        return day(sources[part][0], tag, docs[part]["sha256"][key], part)

    return names, start, stop, windows(start, stop, names, parts, load)

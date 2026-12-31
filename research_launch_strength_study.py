"""V32. Seven-day spot strength, based exclusively on completed six-hour blocks."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from research_launch_adaptive_verify import require
from research_launch_day_input import _root
from research_launch_day_source import origin
from research_launch_day_study import write_rows
from research_launch_panel import safe_npz
from research_launch_strength_features import (
    CHOICES,
    HISTORY,
    STEP,
    TABLE,
    packet,
    screen,
)
from research_launch_universe_book import Book
from research_launch_universe_cash import STRENGTH
from research_launch_universe_data import ACTIVE, day, label, read_seal
from research_launch_universe_features import DAY
from research_launch_universe_source import begin_ms
from research_launch_universe_study import export

DATES = {
    "past": (origin("2024-12-01"), origin("2025-05-31")),
    "year": (origin("2025-07-01"), origin("2026-07-01")),
    "next": (origin("2026-07-16"), origin("2026-12-30")),
}


def stream(home: Path, doc, series: str, names, start: int, stop: int):
    """Reindex UTC+8 files onto a Moscow clock, without filling any quote."""
    from datetime import UTC, datetime

    require(
        start % DAY == origin("2024-12-01") % DAY
        and stop > start
        and (stop - start) % STEP == 0,
        "unaligned stream",
    )
    lookup = {k: j for j, k in enumerate(names)}
    take = dest = np.array([], dtype=int)
    current = None
    source = None
    for left in range(start, stop, STEP):
        block = np.full((STEP, len(names), 6), np.nan)
        pos = 0
        while pos < STEP:
            tick = left + pos
            tag = datetime.fromtimestamp(tick * 300 + 8 * 3600, UTC).date().isoformat()
            if tag != current:
                pin = doc["sha256"][label(tag, series)]
                keys, source = day(home, tag, pin, series)
                take = np.array([i for i, k in enumerate(keys) if k in lookup], int)
                dest = np.array([lookup[keys[i]] for i in take], int)
                current = tag
            idx = tick - begin_ms(tag) // 300000
            require(0 <= idx < DAY, "archive alignment")
            if source is None:
                raise ValueError("missing source")
            count = min(STEP - pos, DAY - idx)
            block[pos : pos + count, dest] = source[idx : idx + count, take]
            pos += count
        block.flags.writeable = False
        yield left, block


def experiment(series, pin, names, start, stop, blocks, destination: Path):
    out = _root(destination.parent, destination.name)
    require(not out.exists() or not any(out.iterdir()), "fresh output required")
    require(
        start % DAY == DATES["year"][0] % DAY
        and start < stop
        and (stop - start) % DAY == 0,
        "partial session",
    )
    books = {
        k: Book("strength", k, names, start, stop, decimal_thresholds=True)
        for k in STRENGTH
    }
    history: deque[np.ndarray] = deque(maxlen=HISTORY)
    windows = defaultdict(list)
    cuts = []
    candidates = []
    clock = start - HISTORY * STEP
    for tick, x in blocks:
        require(
            tick == clock and tick < stop and x.shape == (STEP, len(names), 6),
            "broken stream",
        )
        if tick >= start:
            info, plan, rows = screen(names, np.stack(history))
            for key, value in info.items():
                windows[key].append(value.copy())
            cuts.append(
                {
                    "tick": tick,
                    "full": int(info["full"].sum()),
                    "liquid_count": int(info["liquid"].sum()),
                    "cohort": len(rows),
                    **{k: "|".join(names[j] for j in plan[k]) for k in CHOICES},
                }
            )
            candidates.extend({"tick": tick, **row} for row in rows)
            for policy, book in books.items():
                for i in plan.get(policy, plan["persistent"]):
                    book.request(
                        tick, i, float(info["price"][i]), float(info["hour"][i])
                    )
            # The execution block is read only after every reservation has been made.
            for offset, row in enumerate(x):
                for book in books.values():
                    book.advance(tick + offset, row)
        history.append(packet(x))
        clock += STEP
    require(clock == stop and len(cuts) == (stop - start) // STEP, "incomplete clock")
    out.mkdir(exist_ok=True, parents=True)
    write_rows(out / "cuts.csv", cuts)
    write_rows(out / "candidates.csv", candidates, ("tick", *TABLE))
    safe_npz(
        out / "panel.npz",
        names=np.asarray(names, dtype=str),
        tick=np.asarray([r["tick"] for r in cuts], dtype=np.int64),
        **{k: np.stack(v) for k, v in windows.items()},
    )
    stats = {
        "series": series,
        "slices": len(cuts),
        "candidates": len(candidates),
        "max_simultaneous": max(c["liquid_count"] for c in cuts),
        "max_full": max(c["full"] for c in cuts),
        "decisions": {
            k: sum(len(r[k].split("|")) for r in cuts if r[k]) for k in CHOICES
        },
        "exposure": {
            k: sum(
                int(
                    day_row["bought"] > 0
                    or day_row["closed"] > 0
                    or day_row["remaining"] > 0
                )
                for day_row in book.days
            )
            for k, book in books.items()
        },
    }
    return export(
        out, "strength", pin, books, stats, ["cuts.csv", "candidates.csv", "panel.npz"]
    )


def run(series: str, data: Path, pin: str, destination: Path):
    require(series in DATES, "unknown calendar")
    first, end = DATES[series]
    doc = read_seal(data, pin, series)
    require(doc.get("aggregation") == ACTIVE, "traded minute aggregation required")
    names = tuple(doc["active"])
    blocks = stream(data, doc, series, names, first - HISTORY * STEP, end)
    return experiment(series, pin, names, first, end, blocks, destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("series", choices=tuple(DATES))
    p.add_argument("data", type=Path)
    p.add_argument("pin")
    p.add_argument("destination", type=Path)
    doc = run(**vars(p.parse_args()))
    for k, r in doc["accounts"].items():
        print(k, r["orders"], r["bought"], r["won"], r["hit"], r["final"], r["worst"])

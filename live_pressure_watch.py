"""Read-only market observer using the same setup as the historical replay.

The local observation store has no reference to the outbox or to account
credentials. Outcomes are endpoint returns, never labelled as profitable fills.
"""

from __future__ import annotations

import re
from contextlib import closing

import numpy as np

from pressure_policy import HORIZON, STEP, assemble, valid_arrays

MODEL = "pressure-v3"


def closed(frame, stamp):
    if len(frame) < 48:
        return None
    tail = frame.tail(48)
    times = [d.timestamp() for d in tail["ts"]]
    if times != list(range(stamp - 48 * 300, stamp, 300)):
        return None
    return tail[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)


class PressureWatch:
    def __init__(self, connect):
        self.connect = connect
        with closing(connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS pressure_watch (
                  model TEXT NOT NULL, venue TEXT NOT NULL, symbol TEXT NOT NULL,
                  decision INTEGER NOT NULL, seen REAL NOT NULL, reference REAL NOT NULL,
                  pressure REAL NOT NULL, regime INTEGER NOT NULL, distance REAL NOT NULL,
                  eligible INTEGER NOT NULL, return_6h REAL, settled REAL,
                  PRIMARY KEY(model,venue,symbol,decision)
                );
                CREATE INDEX IF NOT EXISTS pressure_pending
                  ON pressure_watch(model,venue,decision) WHERE settled IS NULL;
            """)

    def observe(self, venue, frames, symbols, *, now: float) -> dict[str, int]:
        cutoff = int(now // 300) * 300
        fresh = now - cutoff < 60 and cutoff % STEP == 0
        stats = {"new": 0, "settled": 0, "ideas": 0, "valid": 0}
        # Never request more markets or defer card delivery for this study.
        if cutoff % STEP:
            return stats
        expected = set(symbols) | {"BTC/USDT"}
        data = {}
        for (pair, interval, _), (stamp, frame) in frames.items():
            if (
                interval == "5m"
                and stamp == cutoff
                and pair in expected
                and re.fullmatch(r"[A-Z0-9]{2,18}/USDT", pair)
                and pair not in data
            ):
                arr = closed(frame, stamp)
                if arr is not None and valid_arrays(arr).all():
                    data[pair] = arr
        if not data:
            return stats
        observations = []
        settlements = []
        btc = data.get("BTC/USDT")
        for symbol, arr in data.items():
            o, h, low, c, _ = arr[-1]
            if 0 < low <= min(o, c) <= max(o, c) <= h:
                settlements.append(
                    (float(c), now, MODEL, venue, symbol, cutoff - HORIZON)
                )
            if not fresh or btc is None or symbol not in symbols:
                continue
            pred = assemble(arr, btc, cutoff, symbol)
            if not np.isfinite(pred.pressure):
                continue
            if pred.reference != float(c) or c <= 0:
                continue
            stats["valid"] += 1
            stats["ideas"] += int(pred.eligible)
            observations.append(
                (
                    MODEL,
                    venue,
                    symbol,
                    cutoff,
                    now,
                    pred.reference,
                    pred.pressure,
                    pred.regime_key,
                    pred.distance,
                    int(pred.eligible),
                )
            )
        with closing(self.connect()) as db, db:
            stats["settled"] = db.executemany(
                """
                UPDATE pressure_watch SET return_6h=?/reference-1, settled=?
                WHERE model=? AND venue=? AND symbol=? AND decision=? AND settled IS NULL
            """,
                settlements,
            ).rowcount
            stats["new"] = db.executemany(
                """
                INSERT OR IGNORE INTO pressure_watch
                (model,venue,symbol,decision,seen,reference,pressure,regime,distance,eligible)
                VALUES(?,?,?,?,?,?,?,?,?,?)
            """,
                observations,
            ).rowcount
        return stats

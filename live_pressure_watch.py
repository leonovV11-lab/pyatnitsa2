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


def watch_digest(connect, venue: str, session_id: int, start: float, now: float) -> str:
    """Only the current session's public screening observations, never a trade."""
    lines = [f"Наблюдения · {venue.upper()} · без рекомендаций"]
    with closing(connect()) as db:
        tables = {
            r[0]
            for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "market_entry_observations" in tables:
            # The same event may be repriced and rejected more than once.
            rows = db.execute(
                """
                WITH latest AS (
                    SELECT symbol,decision,observed_at,
                      ROW_NUMBER() OVER (PARTITION BY symbol,event_id,revision ORDER BY observed_at DESC) AS ordinal
                    FROM market_entry_observations WHERE venue=? AND observed_at>=? AND observed_at<=?
                      AND json_extract(payload,'$.session_id')=?
                )
                SELECT symbol,decision,observed_at FROM latest WHERE ordinal=1 ORDER BY observed_at DESC,symbol
            """,
                (venue, start, now, session_id),
            ).fetchall()
            unknown = sum(row[1] == "observe_unknown" for row in rows)
            weak = sum(row[1] == "observe_weak" for row in rows)
            lines.append(
                f"Проверок разных идей {len(rows)}. Мало истории у {unknown}, слабый результат у {weak}."
            )
            symbols = list(
                dict.fromkeys(
                    row[0]
                    for row in rows
                    if row[1] in {"observe_unknown", "observe_weak"}
                    and re.fullmatch("[A-Z0-9]{1,20}/[A-Z0-9]{1,16}", row[0])
                )
            )
            if symbols:
                lines.append(
                    "Последние отклонённые пары · " + ", ".join(symbols[:4]) + "."
                )
        if "pressure_watch" in tables:
            observed, done, move, late = db.execute(
                """
                SELECT COUNT(*),
                    COUNT(*) FILTER(WHERE settled<=? AND return_6h IS NOT NULL),
                    AVG(return_6h) FILTER(WHERE settled<=?),
                    COUNT(*) FILTER(WHERE decision+?+300<=? AND (settled IS NULL OR settled>?))
                FROM pressure_watch WHERE model=? AND venue=? AND decision>=? AND seen<=? AND eligible=1
            """,
                (now, now, HORIZON, now, now, MODEL, venue, start, now),
            ).fetchone()
            lines.append(
                f"V3 за сессию · идей {observed}, завершено {done}, нет итоговой свечи у {late}."
            )
            if move is not None:
                lines.append(
                    f"Среднее изменение цены за 6 часов {move * 100:+.2f}%. Комиссии и исполнение не учтены."
                )
        else:
            lines.append("Наблюдения V3 не подключены.")
    lines.append(
        "Данные об идеях не входят в PnL. Для карточки нужна положительная история сопоставимых исполнений."
    )
    return "\n".join(lines)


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

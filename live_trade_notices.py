"""Durable delivery attempts for position alerts and end-of-session reports."""

import json
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from sqlite3 import Connection

_ATTEMPT_LEASE = 45


@dataclass(frozen=True)
class TradeNotice:
    identity: str
    payload: dict
    attempts: int


class TradeNotices:
    def __init__(self, connect: Callable[[], Connection]):
        self.connect = connect
        with closing(connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS trade_notices (
                    route TEXT NOT NULL, identity TEXT NOT NULL, payload TEXT NOT NULL, state TEXT NOT NULL,
                    ready_at REAL NOT NULL, started_at REAL, attempts INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY(route,identity)
                );
                CREATE INDEX IF NOT EXISTS trade_notices_due ON trade_notices(route,state,ready_at);
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(trade_notices)")}
            if "sent_at" not in columns:
                db.execute("ALTER TABLE trade_notices ADD COLUMN sent_at REAL")

    def enqueue(
        self, route: str, identity: str, payload: dict, *, as_of: float, db: Connection | None = None,
    ) -> bool:
        if db is None:
            with closing(self.connect()) as connection, connection:
                return self.enqueue(route, identity, payload, as_of=as_of, db=connection)
        return bool(db.execute("""
            INSERT OR IGNORE INTO trade_notices(route,identity,payload,state,ready_at) VALUES(?,?,?,'pending',?)
        """, (route, identity, json.dumps(payload, ensure_ascii=False, allow_nan=False), as_of)).rowcount)

    @staticmethod
    def replaceable_weekly_prompt(db: Connection, route: str, prefix: str, previous: int, current_id: str) -> bool:
        """Retire only legacy prompts known not to have been sent. Caller holds the write transaction."""
        legacy = (prefix + "5", prefix + "10")
        rows = dict(db.execute("""
            SELECT identity,state FROM trade_notices WHERE route=? AND identity IN (?,?,?)
        """, (route, *legacy, current_id)))
        if (current_id in rows or prefix + str(previous) not in rows
                or any(s not in ("pending", "prepared", "superseded") for s in rows.values())):
            return False
        db.execute("""
            UPDATE trade_notices SET state='superseded' WHERE route=? AND identity IN (?,?)
            AND state IN ('pending','prepared')
        """, (route, *legacy))
        return True

    def retire_unsent(self, route: str, notice: TradeNotice) -> None:
        """A legacy question claimed by this worker has not reached the transport yet."""
        with closing(self.connect()) as db, db:
            db.execute("""
                UPDATE trade_notices SET state='superseded'
                WHERE route=? AND identity=? AND state='prepared' AND attempts=?
            """, (route, notice.identity, notice.attempts))

    def claim(self, route: str, *, as_of: float) -> TradeNotice | None:
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                UPDATE trade_notices SET state='pending',ready_at=?
                WHERE route=? AND state='prepared' AND started_at<=?
            """, (as_of, route, as_of - _ATTEMPT_LEASE))
            db.execute("""
                UPDATE trade_notices SET state='unconfirmed'
                WHERE route=? AND state='sending' AND started_at<=?
            """, (route, as_of - _ATTEMPT_LEASE))
            row = db.execute("""
                SELECT identity,payload,attempts FROM trade_notices
                WHERE route=? AND state='pending' AND ready_at<=? ORDER BY ready_at,identity LIMIT 1
            """, (route, as_of)).fetchone()
            if row is None:
                return None
            db.execute("""
                UPDATE trade_notices SET state='prepared',started_at=?,attempts=attempts+1
                WHERE route=? AND identity=?
            """, (as_of, route, row[0]))
            return TradeNotice(row[0], json.loads(row[1]), row[2] + 1)

    def mark_sending(self, route: str, notice: TradeNotice, *, as_of: float) -> bool:
        with closing(self.connect()) as db, db:
            return bool(db.execute("""
                UPDATE trade_notices SET state='sending',started_at=?
                WHERE route=? AND identity=? AND state='prepared' AND attempts=? AND started_at>?
            """, (as_of, route, notice.identity, notice.attempts, as_of - _ATTEMPT_LEASE)).rowcount)

    def complete(
        self, route: str, notice: TradeNotice, result: str, *, as_of: float, delay: int = 1,
    ) -> None:
        if result == "rate_limited":
            result = "pending" if notice.attempts < 3 else "rejected"
        if result not in {"pending", "sent", "rejected", "unconfirmed"}:
            raise ValueError("Unknown notice delivery state")
        with closing(self.connect()) as db, db:
            db.execute("""
                UPDATE trade_notices SET state=?,ready_at=?,sent_at=? WHERE route=? AND identity=?
                AND state IN ('prepared','sending') AND attempts=?
            """, (result, as_of + max(1, delay), as_of if result == "sent" else None,
                  route, notice.identity, notice.attempts))

    def health(self, route: str) -> dict[str, int]:
        with closing(self.connect()) as db:
            return dict(db.execute(
                "SELECT state,COUNT(*) FROM trade_notices WHERE route=? GROUP BY state", (route,),
            ))

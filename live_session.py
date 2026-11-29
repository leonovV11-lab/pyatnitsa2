"""Persist the owner's Telegram onboarding and trading session deadlines."""

import re
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from sqlite3 import Connection
from typing import Literal

_MOSCOW_TIME = timezone(timedelta(hours=3))
_UPDATE_RETENTION = 48 * 60 * 60
_BALANCE = re.compile(r"([0-9]{1,12}(?:[.,][0-9]{1,8})?)\s*(?:usdt)?", re.IGNORECASE)
_DURATION = re.compile(r"([0-9]{1,4})\s*(?:(ч|час(?:а|ов)?|h)|м|мин(?:ут(?:а|ы)?)?|m|min)?", re.IGNORECASE)

_BALANCE_PROMPT = "Пятница на связи. Какой баланс в USDT выделяешь на эту сессию? Например, 100 или 25,50."
_DURATION_PROMPT = "Сколько работаем? Напиши число минут или длительность, например 30м или 2ч."
_HELP = "/start — начать или продолжить настройку.\n/status — состояние сессии.\n/stop — завершить сессию."

SessionPhase = Literal["balance", "duration", "active", "ended"]
SessionEvent = Literal["started", "stopped"]


@dataclass(frozen=True)
class Session:
    id: int
    phase: SessionPhase
    budget: Decimal | None = None
    started_at: float | None = None
    ends_at: float | None = None


@dataclass(frozen=True)
class SessionReply:
    text: str
    session: Session | None
    event: SessionEvent | None = None


def _latest(db: Connection, route: str, as_of: float) -> Session | None:
    row = db.execute(
        "SELECT id, phase, budget, started_at, ends_at FROM live_sessions WHERE route=? ORDER BY id DESC LIMIT 1",
        (route,),
    ).fetchone()
    if row is None:
        return None
    session_id, phase, budget, started_at, ends_at = row
    if phase == "active" and ends_at <= as_of:
        phase = "ended"
    return Session(session_id, phase, Decimal(budget) if budget is not None else None, started_at, ends_at)


def has_active_session(db: Connection, route: str, session_id: int, *, as_of: float) -> bool:
    return db.execute(
        "SELECT 1 FROM live_sessions WHERE route=? AND id=? AND phase='active' AND started_at<=? AND ends_at>?",
        (route, session_id, as_of, as_of),
    ).fetchone() is not None


def _budget(text: str) -> Decimal | None:
    if not (match := _BALANCE.fullmatch(text)):
        return None
    amount = Decimal(match[1].replace(",", "."))
    return amount if amount > 0 else None


def _duration(text: str) -> int | None:
    if not (match := _DURATION.fullmatch(text)):
        return None
    minutes = int(match[1]) * (60 if match[2] else 1)
    return minutes if 1 <= minutes <= 1440 else None


def _describe(session: Session | None) -> str:
    if session is None:
        return "Сессии пока нет. Чтобы начать, отправь /start."
    if session.phase == "balance":
        return _BALANCE_PROMPT
    if session.phase == "duration":
        return _DURATION_PROMPT
    if session.phase == "ended":
        return "Сессия завершена. Для новой сессии отправь /start."
    assert session.ends_at is not None and session.budget is not None
    deadline = datetime.fromtimestamp(session.ends_at, _MOSCOW_TIME)
    balance = format(session.budget, "f")
    return f"Сессия активна до {deadline:%d.%m %H:%M} МСК. Бюджет {balance} USDT. Завершить можно командой /stop."


class SessionJournal:
    def __init__(self, connect: Callable[[], Connection]):
        self.connect = connect
        with closing(connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS live_sessions (
                    id INTEGER PRIMARY KEY, route TEXT NOT NULL,
                    phase TEXT NOT NULL CHECK (phase IN ('balance', 'duration', 'active', 'ended')),
                    budget TEXT, started_at REAL, ends_at REAL
                );
                CREATE INDEX IF NOT EXISTS live_sessions_route_id ON live_sessions(route, id DESC);
                CREATE INDEX IF NOT EXISTS live_sessions_due ON live_sessions(route, ends_at)
                    WHERE phase='active';
                CREATE TABLE IF NOT EXISTS live_session_updates (
                    route TEXT NOT NULL, update_id INTEGER NOT NULL, processed_at REAL NOT NULL,
                    PRIMARY KEY (route, update_id)
                );
            """)

    def get(self, route: str, *, as_of: float) -> Session | None:
        """Return the latest session on this route with its effective phase."""
        with closing(self.connect()) as db:
            return _latest(db, route, as_of)

    def active(self, route: str, *, as_of: float) -> Session | None:
        session = self.get(route, as_of=as_of)
        return session if session is not None and session.phase == "active" else None

    def claim_finished(self, route: str, *, as_of: float) -> Session | None:
        """Claim one naturally elapsed session for an at-most-once notice."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id, budget, started_at, ends_at FROM live_sessions "
                "WHERE route=? AND phase='active' AND ends_at<=? ORDER BY ends_at, id LIMIT 1",
                (route, as_of),
            ).fetchone()
            if row is None:
                return None
            session_id, budget, started_at, ends_at = row
            db.execute("UPDATE live_sessions SET phase='ended' WHERE id=?", (session_id,))
            return Session(session_id, "ended", Decimal(budget), started_at, ends_at)

    def handle(self, route: str, update_id: int, text: str, *, as_of: float) -> SessionReply | None:
        """Record the Telegram update and its session change in one SQLite transaction."""
        text = text.strip()
        if not text:
            return None
        command = text.split(maxsplit=1)[0].casefold()
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM live_session_updates WHERE route=? AND processed_at<?",
                       (route, as_of - _UPDATE_RETENTION))
            receipt = db.execute(
                "INSERT OR IGNORE INTO live_session_updates VALUES (?, ?, ?)", (route, update_id, as_of),
            )
            if receipt.rowcount == 0:
                return None
            session = _latest(db, route, as_of)
            return self._apply(db, route, session, command, text, as_of)

    @staticmethod
    def _apply(
        db: Connection, route: str, session: Session | None, command: str, text: str, as_of: float,
    ) -> SessionReply | None:
        if command == "/start":
            if session is None or session.phase == "ended":
                cursor = db.execute("INSERT INTO live_sessions(route, phase) VALUES (?, 'balance')", (route,))
                assert cursor.lastrowid is not None
                session = Session(cursor.lastrowid, "balance")
            return SessionReply(_describe(session), session)
        if command == "/status":
            return SessionReply(_describe(session), session)
        if command == "/help":
            return SessionReply(_HELP, session)
        if command == "/stop":
            if session is None or session.phase == "ended":
                return SessionReply(_describe(session), session)
            db.execute("UPDATE live_sessions SET phase='ended', ends_at=? WHERE id=?", (as_of, session.id))
            session = replace(session, phase="ended", ends_at=as_of)
            return SessionReply(_describe(session), session, "stopped")
        if command.startswith("/") or session is None:
            return None
        if session.phase == "balance":
            if (amount := _budget(text)) is None:
                return SessionReply("Нужна положительная сумма в USDT. Например, 100 или 25,50.", session)
            db.execute("UPDATE live_sessions SET phase='duration', budget=? WHERE id=?", (str(amount), session.id))
            return SessionReply(_DURATION_PROMPT, replace(session, phase="duration", budget=amount))
        if session.phase == "duration":
            if (minutes := _duration(text)) is None:
                return SessionReply("Укажи время от 1 минуты до 24 часов. Например, 30м или 2ч.", session)
            deadline = as_of + minutes * 60
            db.execute(
                "UPDATE live_sessions SET phase='active', started_at=?, ends_at=? WHERE id=?",
                (as_of, deadline, session.id),
            )
            session = replace(session, phase="active", started_at=as_of, ends_at=deadline)
            return SessionReply(_describe(session), session, "started")
        return None

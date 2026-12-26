"""Persist the owner's Telegram onboarding and trading session deadlines."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from sqlite3 import Connection
from typing import TYPE_CHECKING, Literal

from weekly_goal import WEEKLY_PROFIT_TARGET

if TYPE_CHECKING:
    from live_venue_readers import WalletSnapshot

_MOSCOW_TIME = timezone(timedelta(hours=3))
_UPDATE_RETENTION = 48 * 60 * 60
_AMOUNT = r"[0-9]{1,12}(?:[.,][0-9]{1,8})?"
_BALANCE = re.compile(rf"({_AMOUNT})\s*(?:usdt)?", re.IGNORECASE)
_BUDGET_AND_TIME = re.compile(rf"({_AMOUNT}\s*(?:usdt)?)\s*(?:,\s*(.+))?", re.IGNORECASE)
_HOLDING = re.compile(r"([^\W_]{1,32})(?:[ \t]+([0-9]{1,20}(?:[.,][0-9]{1,24})?))?")
_HOLDING_SEPARATOR = re.compile(r"(?<![0-9]),|,(?![0-9])|[;\n]")
_HOUR_UNIT = r"ч|час(?:а|ов)?|h"
_MINUTE_UNIT = r"м|мин(?:ут(?:а|ы)?)?|m|min"
_DURATION = re.compile(
    rf"([0-9]{{1,4}})\s*(?:({_HOUR_UNIT})(?:\s*([0-9]{{1,2}})\s*(?:{_MINUTE_UNIT}))?|(?:{_MINUTE_UNIT}))?",
    re.IGNORECASE,
)
_CLOCK_TIME = re.compile(r"(?:(завтра)\s+)?до\s+([0-9]{1,2}):([0-9]{2})", re.IGNORECASE)

_VENUE_ALIASES = {"окх": "okx", "оккс": "okx", "окикс": "okx", "бинанс": "binance"}
_VENUE_NAMES = {"okx": "OKX", "binance": "Binance"}
_VENUE_PROMPT = "Пятница на связи. На какой бирже сегодня торгуешь?"
_BALANCE_FIELD = "Баланс"
_BUDGET_LIMIT_MESSAGE = "Бюджет больше указанного остатка. Введи сумму в пределах остатка."
_NO_FREE_USDT = ("На торговом счёте нет свободных USDT. "
                 "Если работаешь с другой валютой, укажи её остаток в пересчёте на USDT.")
CUSTOM_TIME_BUTTON = "Своё время"
START_BUTTON = "Начать"
EDIT_BUTTON = "Изменить"
HOLDINGS_NONE_BUTTON = "Нет активов"
HOLDINGS_SKIP_BUTTON = "Пропустить"
WALLET_IMPORT_BUTTON = "Взять данные с биржи"
_HOLDINGS_FIELD = "Стартовые активы"
EDIT_FIELDS = ("Биржа", _BALANCE_FIELD, "Бюджет", "Время", _HOLDINGS_FIELD)
_DURATION_PROMPT = "Сколько работаем? Выбери готовый вариант или нажми «Своё время»."
_CUSTOM_TIME_PROMPT = (
    "Напиши длительность, например 90 или 1ч 25м, либо время окончания по Москве, например «до 19:30».\n"
    "Чтобы закончить после полуночи, напиши «завтра до 00:30». Сессия начнётся после подтверждения."
)
_HELP = "/start — начать или продолжить настройку.\n/status — состояние сессии.\n/stop — завершить сессию."

SessionPhase = Literal["venue", "balance", "budget", "duration", "holdings", "confirm", "active", "ended"]
SessionEvent = Literal["started", "stopped"]
Holdings = tuple[tuple[str, Decimal | None], ...]
_SESSION_COLUMNS = "id, phase, budget, started_at, ends_at, venue, duration_seconds, starting_holdings, available_usdt, end_reason"


@dataclass(frozen=True)
class Session:
    id: int
    phase: SessionPhase
    budget: Decimal | None = None
    started_at: float | None = None
    ends_at: float | None = None
    venue: str | None = None
    duration_seconds: int | None = None
    starting_holdings: Holdings | None = None
    holdings_answered: bool = False
    available_usdt: Decimal | None = None
    end_reason: str | None = None


def session_scan_phase(session: Session | None) -> str:
    """Expose the search prerequisite without logging venue, route or account data."""
    if session is None:
        return "no_session"
    if session.phase == "ended":
        return session.end_reason if session.end_reason in ("expired", "stopped") else "ended"
    if session.venue is None:
        return "no_venue"
    return session.phase


def search_status(session: Session | None) -> str:
    phase = session_scan_phase(session)
    if phase == "active" and session is not None and session.started_at is not None:
        local = datetime.fromtimestamp(session.started_at, _MOSCOW_TIME)
        return f"Старт {local:%d.%m %H:%M} МСК. Поиск разрешён."
    reason = {
        "no_session": "сессии пока нет",
        "no_venue": "биржа не выбрана",
        "balance": "жду баланс",
        "budget": "жду бюджет",
        "duration": "жду срок работы",
        "holdings": "жду ответ о стартовых активах",
        "confirm": "жду подтверждения кнопкой «Начать»",
        "expired": "срок сессии истёк",
        "stopped": "сессия остановлена",
        "ended": "сессия завершена",
    }.get(phase, "проверь настройку сессии")
    return f"Поиск выключен — {reason}."


@dataclass(frozen=True)
class SessionReply:
    text: str
    session: Session | None
    event: SessionEvent | None = None
    venue_options: tuple[str, ...] = ()
    edit_options: bool = False
    wallet_checked: bool = False


def moscow_week_start(as_of: float) -> float:
    """Return Monday 00:00 Moscow time for the week containing as_of."""
    local = datetime.fromtimestamp(as_of, _MOSCOW_TIME)
    monday = local - timedelta(days=local.weekday())
    return monday.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def venue_name(venue: str) -> str:
    return _VENUE_NAMES.get(venue, venue.upper())


def normalize_venue(text: str) -> str:
    label = re.sub(r"^(?:сегодня\s+)?(?:на\s+)?", "", text.strip().casefold())
    return _VENUE_ALIASES.get(label, label)


def _draft_phase(session: Session) -> SessionPhase:
    if session.venue is None:
        return "venue"
    if session.budget is None:
        return "balance" if session.available_usdt is None else "budget"
    if session.duration_seconds is None and session.ends_at is None:
        return "duration"
    if not session.holdings_answered:
        return "holdings"
    return "confirm"


def _restore(row, as_of: float) -> Session:
    session_id, phase, budget, started_at, ends_at, venue, duration_seconds, stored_holdings, available, end_reason = row
    data = json.loads(stored_holdings) if stored_holdings is not None else None
    holdings = (
        tuple((asset, Decimal(amount) if amount is not None else None) for asset, amount in data)
        if data is not None else None
    )
    session = Session(session_id, phase, Decimal(budget) if budget is not None else None,
                      started_at, ends_at, venue, duration_seconds, holdings, stored_holdings is not None,
                      Decimal(available) if available is not None else None, end_reason)
    if phase == "active" and ends_at <= as_of:
        return replace(session, phase="ended", end_reason="expired")
    if phase in {"balance", "duration"}:
        return replace(session, phase=_draft_phase(session))
    return session


def _latest(db: Connection, route: str, as_of: float) -> Session | None:
    row = db.execute(
        f"SELECT {_SESSION_COLUMNS} FROM live_sessions WHERE route=? ORDER BY id DESC LIMIT 1",
        (route,),
    ).fetchone()
    return _restore(row, as_of) if row is not None else None


def has_active_session(db: Connection, route: str, session_id: int, *, as_of: float) -> bool:
    return db.execute(
        "SELECT 1 FROM live_sessions WHERE route=? AND id=? AND phase='active' AND started_at<=? AND ends_at>?",
        (route, session_id, as_of, as_of),
    ).fetchone() is not None


def _budget(text: str) -> Decimal | None:
    text = re.sub(r"^(?:у меня|на балансе|доступно|на сессию|выделяю)\s+", "", text, flags=re.IGNORECASE)
    if not (match := _BALANCE.fullmatch(text)):
        return None
    amount = Decimal(match[1].replace(",", "."))
    return amount if amount > 0 else None


def _parse_holdings(text: str) -> Holdings:
    text = re.sub(r"^(?:у меня (?:уже )?есть|(?:сейчас )?держу|в наличии)\s+", "", text, flags=re.IGNORECASE)
    if text.casefold() in {"нет", "пусто", "ничего", HOLDINGS_NONE_BUTTON.casefold()}:
        return ()
    if text.casefold() in {START_BUTTON.casefold(), EDIT_BUTTON.casefold()}:
        raise ValueError("Expected starting assets")
    parts = _HOLDING_SEPARATOR.split(text)
    if len(parts) == 1 and all(token.isalnum() and any(char.isalpha() for char in token) for token in text.split()):
        parts = text.split()
    holdings: dict[str, Decimal | None] = {}
    for part in parts:
        match = _HOLDING.fullmatch(part.strip())
        if match is None or not any(char.isalpha() for char in match[1]):
            raise ValueError("Invalid starting asset")
        asset = match[1].upper()
        quantity = Decimal(match[2].replace(",", ".")) if match[2] is not None else None
        if asset in {"NAN", "INF", "INFINITY"} or asset in holdings or (quantity is not None and quantity <= 0):
            raise ValueError("Repeated asset or invalid quantity")
        holdings[asset] = quantity
    return tuple(holdings.items())


def _holdings_text(session: Session) -> str:
    if session.starting_holdings is None:
        return "Стартовые активы пока неизвестны."
    if not session.starting_holdings:
        return "Ты указал, что стартовых активов нет."
    names = [
        f"{asset} {amount:f}" if amount is not None else asset
        for asset, amount in session.starting_holdings[:8]
    ]
    extra = len(session.starting_holdings) - len(names)
    suffix = f" и ещё {extra}" if extra else ""
    return f"Стартовые активы · {', '.join(names)}{suffix}."


def _time_limit(text: str, as_of: float) -> tuple[int | None, float | None] | None:
    if match := _CLOCK_TIME.fullmatch(text):
        hour, minute = int(match[2]), int(match[3])
        if hour >= 24 or minute >= 60:
            return None
        local_now = datetime.fromtimestamp(as_of, _MOSCOW_TIME)
        local_end = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if match[1]:
            local_end += timedelta(days=1)
        deadline = local_end.timestamp()
        return (None, deadline) if 60 <= deadline - as_of <= 86400 else None
    if match := _DURATION.fullmatch(text):
        extra_minutes = int(match[3] or 0)
        if extra_minutes >= 60:
            return None
        seconds = (int(match[1]) * (60 if match[2] else 1) + extra_minutes) * 60
        return (seconds, None) if 60 <= seconds <= 86400 else None
    return None


def _describe(session: Session | None) -> str:
    if session is None:
        return "Сессии пока нет. Чтобы начать, отправь /start."
    if session.phase == "active" and session.venue is None:
        return "В старой сессии нет биржи. Заверши её через /stop и отправь /start."
    if session.phase == "venue":
        return _VENUE_PROMPT
    if session.phase == "balance":
        assert session.venue is not None
        return (f"Сколько свободных USDT у тебя сейчас на {venue_name(session.venue)}? "
                "Если свободные средства в другой валюте, укажи их сумму в пересчёте на USDT.")
    if session.phase == "budget":
        assert session.available_usdt is not None
        return f"Сколько USDT выделяешь на эту сессию из доступных {session.available_usdt:f}?"
    if session.phase == "duration":
        return _DURATION_PROMPT
    if session.phase == "holdings":
        assert session.venue is not None
        return (f"Какая крипта у тебя уже есть на {venue_name(session.venue)}? "
                "Напиши, например, BTC 0,002, ETH 0.15 или просто BTC, ETH.")
    if session.phase == "ended":
        return "Сессия завершена. Для новой сессии отправь /start."
    assert session.venue is not None and session.budget is not None
    label = venue_name(session.venue)
    balance = format(session.budget, "f")
    available = f"Доступно {session.available_usdt:f} USDT. " if session.available_usdt is not None else ""
    amounts = f"{available}Бюджет сессии {balance} USDT."
    if session.phase == "confirm":
        if session.duration_seconds is not None:
            timing = f"{session.duration_seconds // 60} мин с момента запуска"
        else:
            assert session.ends_at is not None
            target = datetime.fromtimestamp(session.ends_at, _MOSCOW_TIME)
            timing = f"до {target:%d.%m %H:%M} МСК"
        return (f"{label} · спот · {timing}.\n{amounts}\n{_holdings_text(session)}\n"
                f"Цель на неделю · +{WEEKLY_PROFIT_TARGET:.0%} от бюджета первой сессии недели "
                f"на {label}. Считаю чистый итог закрытых сделок после комиссий. "
                "Итог за неделю — /week.\nНачинаем?")
    assert session.ends_at is not None and session.budget is not None
    deadline = datetime.fromtimestamp(session.ends_at, _MOSCOW_TIME)
    return (f"Сессия на {label} активна до {deadline:%d.%m %H:%M} МСК. "
            f"{amounts} {_holdings_text(session)} Завершить можно командой /stop.")


class SessionJournal:
    def __init__(self, connect: Callable[[], Connection], *, venues: tuple[str, ...] = ("okx", "binance")):
        self.connect = connect
        self.venues = tuple(dict.fromkeys(venues))
        if not self.venues:
            raise ValueError("At least one venue is required")
        with closing(connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS live_sessions (
                    id INTEGER PRIMARY KEY, route TEXT NOT NULL,
                    phase TEXT NOT NULL CHECK (phase IN ('balance', 'duration', 'active', 'ended')),
                    budget TEXT, started_at REAL, ends_at REAL,
                    venue TEXT, duration_seconds INTEGER, starting_holdings TEXT, available_usdt TEXT, end_reason TEXT
                );
                CREATE INDEX IF NOT EXISTS live_sessions_route_id ON live_sessions(route, id DESC);
                CREATE INDEX IF NOT EXISTS live_sessions_due ON live_sessions(route, ends_at)
                    WHERE phase='active';
                CREATE TABLE IF NOT EXISTS live_weekly_targets (
                    route TEXT NOT NULL, venue TEXT NOT NULL, week_start REAL NOT NULL,
                    percent INTEGER NOT NULL, reached_at REAL NOT NULL,
                    PRIMARY KEY (route, venue, week_start)
                );
                CREATE TABLE IF NOT EXISTS live_session_updates (
                    route TEXT NOT NULL, update_id INTEGER NOT NULL, processed_at REAL NOT NULL,
                    PRIMARY KEY (route, update_id)
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(live_sessions)")}
            if "venue" not in columns:
                db.execute("ALTER TABLE live_sessions ADD COLUMN venue TEXT")
                db.execute("UPDATE live_sessions SET venue='okx' WHERE started_at IS NOT NULL")
            if "duration_seconds" not in columns:
                db.execute("ALTER TABLE live_sessions ADD COLUMN duration_seconds INTEGER")
            if "starting_holdings" not in columns:
                db.execute("ALTER TABLE live_sessions ADD COLUMN starting_holdings TEXT")
            if "available_usdt" not in columns:
                db.execute("ALTER TABLE live_sessions ADD COLUMN available_usdt TEXT")
            if "end_reason" not in columns:
                db.execute("ALTER TABLE live_sessions ADD COLUMN end_reason TEXT")

    def enable_venue(self, venue: str) -> None:
        if venue not in self.venues:
            self.venues = (*self.venues, venue)

    def get(self, route: str, *, as_of: float) -> Session | None:
        """Return the latest session on this route with its effective phase."""
        with closing(self.connect()) as db:
            return _latest(db, route, as_of)

    def active(self, route: str, *, as_of: float, db: Connection | None = None) -> Session | None:
        session = _latest(db, route, as_of) if db is not None else self.get(route, as_of=as_of)
        if (session is None or session.phase != "active" or session.started_at is None
                or session.ends_at is None or not session.started_at <= as_of < session.ends_at):
            return None
        return session

    @staticmethod
    def weekly_target_level(db: Connection, route: str, venue: str, *, week_start: float) -> int:
        row = db.execute(
            "SELECT percent FROM live_weekly_targets WHERE route=? AND venue=? AND week_start=?",
            (route, venue, week_start),
        ).fetchone()
        return int(row[0]) if row is not None else 0

    @staticmethod
    def first_budget(db: Connection, route: str, venue: str, *, start: float, end: float) -> Decimal | None:
        row = db.execute("""
            SELECT budget FROM live_sessions WHERE route=? AND venue=? AND started_at BETWEEN ? AND ?
            AND budget IS NOT NULL ORDER BY started_at,id LIMIT 1
        """, (route, venue, start, end)).fetchone()
        return Decimal(row[0]) if row is not None else None

    def reportable(self, route: str, *, as_of: float, session_id: int | None = None) -> Session | None:
        """Find a started session without letting a new draft hide previous history."""
        with closing(self.connect()) as db:
            if session_id is None:
                row = db.execute(
                    f"SELECT {_SESSION_COLUMNS} FROM live_sessions WHERE route=? AND started_at IS NOT NULL "
                    "ORDER BY id DESC LIMIT 1", (route,),
                ).fetchone()
            else:
                row = db.execute(
                    f"SELECT {_SESSION_COLUMNS} FROM live_sessions WHERE route=? AND started_at IS NOT NULL AND id=?",
                    (route, session_id),
                ).fetchone()
        return _restore(row, as_of) if row is not None else None

    def claim_finished(
        self, route: str, *, as_of: float, enqueue: Callable[[Connection, Session], None] | None = None,
    ) -> Session | None:
        """Claim one naturally elapsed session and persist its notice in the same transaction."""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                f"SELECT {_SESSION_COLUMNS} FROM live_sessions "
                "WHERE route=? AND phase='active' AND ends_at<=? ORDER BY ends_at, id LIMIT 1",
                (route, as_of),
            ).fetchone()
            if row is None:
                return None
            session = _restore(row, as_of)
            db.execute("UPDATE live_sessions SET phase='ended', end_reason='expired' WHERE id=?", (session.id,))
            if enqueue is not None:
                enqueue(db, session)
            return session

    def handle(
        self, route: str, update_id: int, text: str, *, as_of: float,
        wallet: tuple[Session, WalletSnapshot | None] | None = None,
        expected_session_id: int | None = None,
    ) -> SessionReply | None:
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
            if expected_session_id is not None and (
                session is None or session.id != expected_session_id or session.phase != "active"
            ):
                return self._reply(db, route, session, "Этот выбор относится к другой сессии.")
            if wallet is None:
                return self._apply(db, route, session, command, text, as_of)
            expected, snapshot = wallet
            if session != expected:
                return self._reply(db, route, session, "Настройки сессии изменились. Повтори действие.")
            if snapshot is None:
                reply = self._apply(db, route, session, command, text, as_of)
            elif command == "/start" or text.casefold() == WALLET_IMPORT_BUTTON.casefold():
                reply = self._import_wallet(db, route, expected, snapshot)
            else:
                reply = self._update_draft(db, route, expected, text, as_of, wallet=snapshot)
            return replace(reply, wallet_checked=True) if reply is not None else None

    @staticmethod
    def _with_wallet(session: Session, snapshot: WalletSnapshot, *, read_balance: bool) -> Session:
        available = (snapshot.available_usdt or None) if read_balance else session.available_usdt
        budget = session.budget
        if read_balance and budget is not None and budget > snapshot.available_usdt:
            budget = None
        return replace(session, available_usdt=available, budget=budget,
                       starting_holdings=snapshot.holdings, holdings_answered=True)

    def _import_wallet(
        self, db: Connection, route: str, session: Session, snapshot: WalletSnapshot,
    ) -> SessionReply:
        if session.phase not in {"balance", "holdings"}:
            return self._reply(db, route, session)
        saved = self._save(db, route, self._with_wallet(session, snapshot, read_balance=session.phase == "balance"))
        if session.phase == "balance" and not snapshot.available_usdt:
            return replace(saved, text=_NO_FREE_USDT)
        return saved

    def _apply(
        self, db: Connection, route: str, session: Session | None, command: str, text: str, as_of: float,
    ) -> SessionReply | None:
        if command == "/start":
            if session is None or session.phase == "ended":
                cursor = db.execute("INSERT INTO live_sessions(route, phase) VALUES (?, 'balance')", (route,))
                assert cursor.lastrowid is not None
                session = Session(cursor.lastrowid, "venue")
            return self._reply(db, route, session)
        if command == "/status":
            return self._reply(db, route, session)
        if command == "/help":
            return SessionReply(_HELP, session)
        if command == "/stop":
            if session is None or session.phase == "ended":
                return SessionReply(_describe(session), session)
            db.execute("UPDATE live_sessions SET phase='ended', end_reason='stopped', ends_at=? WHERE id=?", (as_of, session.id))
            session = replace(session, phase="ended", ends_at=as_of, end_reason="stopped")
            return SessionReply(_describe(session), session, "stopped")
        if command.startswith("/") or session is None or session.phase in {"active", "ended"}:
            return None
        return self._update_draft(db, route, session, text, as_of)

    def _reply(self, db: Connection, route: str, session: Session | None, text: str | None = None) -> SessionReply:
        options: tuple[str, ...] = ()
        if session is not None and session.phase == "venue":
            venues = list(self.venues)
            previous = db.execute(
                "SELECT venue FROM live_sessions WHERE route=? AND started_at IS NOT NULL ORDER BY id DESC LIMIT 1",
                (route,),
            ).fetchone()
            if previous and previous[0] in venues:
                venues.remove(previous[0])
                venues.insert(0, previous[0])
            options = tuple(venue_name(venue) for venue in venues)
        return SessionReply(text or _describe(session), session, venue_options=options)

    def _save(self, db: Connection, route: str, session: Session) -> SessionReply:
        # Keep the original SQLite phase constraint. Draft steps follow from their saved inputs.
        phase = "balance" if session.budget is None else "duration"
        holdings = session.starting_holdings
        snapshot = (
            [(asset, str(amount) if amount is not None else None) for asset, amount in holdings]
            if holdings is not None else None
        )
        db.execute(
            "UPDATE live_sessions SET phase=?, venue=?, budget=?, duration_seconds=?, ends_at=?, "
            "starting_holdings=?, available_usdt=? WHERE id=?",
            (phase, session.venue, str(session.budget) if session.budget is not None else None,
             session.duration_seconds, session.ends_at,
             json.dumps(snapshot, ensure_ascii=False) if session.holdings_answered else None,
             str(session.available_usdt) if session.available_usdt is not None else None, session.id),
        )
        return self._reply(db, route, replace(session, phase=_draft_phase(session)))

    def _update_draft(
        self, db: Connection, route: str, session: Session, text: str, as_of: float, *,
        wallet: WalletSnapshot | None = None,
    ) -> SessionReply:
        token = text.casefold()
        if session.phase == "confirm":
            if token == START_BUTTON.casefold():
                return self._start(db, route, session, as_of)
            if token == EDIT_BUTTON.casefold():
                return SessionReply("Что поменяем?", session, edit_options=True)
            if token == "биржа":
                return self._save(db, route, replace(session, venue=None, budget=None, available_usdt=None,
                                                     starting_holdings=None, holdings_answered=False))
            if token == _BALANCE_FIELD.casefold():
                return self._save(db, route, replace(session, available_usdt=None, budget=None))
            if token == "бюджет":
                return self._save(db, route, replace(session, budget=None))
            if token == "время":
                return self._save(db, route, replace(session, ends_at=None, duration_seconds=None))
            if token == _HOLDINGS_FIELD.casefold():
                return self._save(db, route, replace(session, starting_holdings=None, holdings_answered=False))

        venue_text, separator, remainder = text.partition(",")
        chosen = normalize_venue(venue_text)
        if chosen in self.venues:
            settings = replace(session, venue=chosen)
            if chosen != session.venue:
                settings = replace(settings, budget=None, available_usdt=None,
                                   starting_holdings=None, holdings_answered=False)
            budget_error = None
            if wallet is not None:
                settings = self._with_wallet(settings, wallet, read_balance=True)
                if not wallet.available_usdt:
                    budget_error = _NO_FREE_USDT
            if separator:
                more = remainder.strip()
                if match := _BUDGET_AND_TIME.fullmatch(more):
                    if (amount := _budget(match[1].strip())) is not None and budget_error is None:
                        if settings.available_usdt is not None and amount > settings.available_usdt:
                            if wallet is None:
                                return self._reply(db, route, session, _BUDGET_LIMIT_MESSAGE)
                            budget_error = _BUDGET_LIMIT_MESSAGE
                        else:
                            settings = replace(settings, budget=amount)
                    more = (match[2] or "").strip()
                if more and (timing := _time_limit(more, as_of)) is not None:
                    settings = replace(settings, duration_seconds=timing[0], ends_at=timing[1])
            saved = self._save(db, route, settings)
            return replace(saved, text=budget_error) if budget_error else saved

        if session.phase in {"balance", "budget"}:
            amount = _budget(text)
            if amount is None:
                return self._reply(db, route, session, "Нужна положительная сумма в USDT. Например, 100 или 25,50.")
            if session.phase == "balance":
                return self._save(db, route, replace(session, available_usdt=amount))
            if session.available_usdt is not None and amount > session.available_usdt:
                return self._reply(db, route, session, _BUDGET_LIMIT_MESSAGE)
            return self._save(db, route, replace(session, budget=amount))
        if session.phase == "duration":
            if token.replace("ё", "е") == "свое время":
                return self._reply(db, route, session, _CUSTOM_TIME_PROMPT)
            if (timing := _time_limit(text, as_of)) is not None:
                return self._save(db, route, replace(session, duration_seconds=timing[0], ends_at=timing[1]))
            return self._reply(db, route, session, f"Сессия может длиться от 1 минуты до 24 часов.\n{_CUSTOM_TIME_PROMPT}")
        if session.phase == "holdings":
            try:
                holdings = None if token == HOLDINGS_SKIP_BUTTON.casefold() else _parse_holdings(text)
            except ValueError:
                return self._reply(db, route, session, "Укажи каждый актив один раз. Например, BTC 0,002, ETH 0.15.")
            return self._save(db, route, replace(session, starting_holdings=holdings, holdings_answered=True))
        if session.phase == "venue":
            return self._reply(
                db, route, session, "Выбери площадку из списка. Можешь сразу написать биржу, бюджет и время через запятую.",
            )
        return self._reply(db, route, session)

    def _start(self, db: Connection, route: str, session: Session, as_of: float) -> SessionReply:
        deadline = as_of + session.duration_seconds if session.duration_seconds is not None else session.ends_at
        if deadline is None or not 60 <= deadline - as_of <= 86400:
            updated = self._save(db, route, replace(session, duration_seconds=None, ends_at=None))
            return replace(updated, text=f"К выбранному времени уже меньше минуты.\n{_DURATION_PROMPT}")
        if session.venue not in self.venues:
            return self._save(db, route, replace(session, venue=None, budget=None, available_usdt=None,
                                                 starting_holdings=None, holdings_answered=False))
        if session.available_usdt is not None and (session.budget is None or session.budget > session.available_usdt):
            updated = self._save(db, route, replace(session, budget=None))
            return replace(updated, text=_BUDGET_LIMIT_MESSAGE)
        db.execute(
            "UPDATE live_sessions SET phase='active', started_at=?, ends_at=? WHERE id=?",
            (as_of, deadline, session.id),
        )
        session = replace(session, phase="active", started_at=as_of, ends_at=deadline)
        return SessionReply(_describe(session), session, "started")

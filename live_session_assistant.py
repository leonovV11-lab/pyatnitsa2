"""Compose owner-only Telegram session prompts and fill-based reports."""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from telegram import ReplyKeyboardMarkup

from live_session import (
    CUSTOM_TIME_BUTTON,
    EDIT_BUTTON,
    EDIT_FIELDS,
    HOLDINGS_NONE_BUTTON,
    HOLDINGS_SKIP_BUTTON,
    START_BUTTON,
    Session,
    SessionJournal,
    venue_name,
)
from live_session_pnl import FillHistoryUnavailable, SessionPnl

_SESSION_KEYS = {
    "balance": (("/stop",),),
    "budget": (("/stop",),),
    "duration": (("30м", "1ч", "2ч"), (CUSTOM_TIME_BUTTON, "/stop")),
    "holdings": ((HOLDINGS_NONE_BUTTON, HOLDINGS_SKIP_BUTTON), ("/stop",)),
    "confirm": ((START_BUTTON, EDIT_BUTTON), ("/stop",)),
    "active": (("/status", "/pnl", "/day"), ("/stop",)),
    "ended": (("/start", "/pnl", "/day"),),
}


class FillReader(Protocol):
    async def report(self, *, start: float, end: float) -> SessionPnl: ...


@dataclass(frozen=True)
class AssistantReply:
    text: str
    keyboard: ReplyKeyboardMarkup
    wake: bool = False


class SessionAssistant:
    def __init__(
        self, journal: SessionJournal, route: str, fills: Mapping[str, FillReader] | FillReader | None,
        count_sent: Callable[[str, int], int], *, position_report: Callable[[Session], str] | None = None,
        read_venues: Collection[str] = (),
    ):
        self.journal = journal
        self.route = route
        self.fills: Mapping[str, FillReader] = (
            fills if isinstance(fills, Mapping) else ({"okx": fills} if fills is not None else {})
        )
        self.count_sent = count_sent
        self.position_report = position_report
        self.read_venues = set(read_venues) | self.fills.keys()

    def _keyboard(
        self, session: Session | None, *, venues: tuple[str, ...] = (), edit: bool = False,
    ) -> ReplyKeyboardMarkup:
        phase = session.phase if session is not None else ""
        if phase == "venue":
            keys = (venues or tuple(venue_name(venue) for venue in self.journal.venues), ("/stop",))
        elif edit:
            keys = (EDIT_FIELDS[:3], EDIT_FIELDS[3:], ("/status", "/stop"))
        else:
            keys = _SESSION_KEYS.get(phase, (("/start", "/help"),))
        return ReplyKeyboardMarkup(keys, resize_keyboard=True)

    async def handle(self, update_id: int, text: str, *, as_of: float) -> AssistantReply | None:
        command, _, argument = text.strip().partition(" ")
        command = command.casefold()
        if command == "/pnl":
            current = self.journal.get(self.route, as_of=as_of)
            argument = argument.strip()
            if argument and not (argument.isascii() and argument.isdecimal() and len(argument) <= 18):
                return AssistantReply("Укажи номер сессии, например /pnl 12.", self._keyboard(current))
            session = self.journal.reportable(self.route, as_of=as_of, session_id=int(argument) if argument else None)
            text = await self.report(session, as_of=as_of)
            return AssistantReply(text, self._keyboard(current))
        reply = self.journal.handle(self.route, update_id, text, as_of=as_of)
        if reply is None:
            return None
        body = reply.text
        if reply.event == "started":
            body = f"🟢 {body}\nКак появится подходящая ситуация, пришлю карточку с графиком."
        elif reply.event == "stopped" and reply.session is not None and reply.session.started_at is not None:
            body = await self.report(reply.session, as_of=as_of)
        elif command == "/help":
            body += "\n/pnl — отчёт по сделкам. /pnl 12 — отчёт по сессии №12."
        if (
            reply.session is not None and reply.session.venue is not None
            and reply.session.phase in {"confirm", "active"} and reply.session.venue not in self.read_venues
        ):
            body += "\nСигналы и графики доступны. Для расчёта объёма и фактического PnL подключи Read биржи."
        return AssistantReply(
            body, self._keyboard(reply.session, venues=reply.venue_options, edit=reply.edit_options),
            wake=reply.event is not None,
        )

    async def finished(self, *, as_of: float) -> AssistantReply | None:
        session = self.journal.claim_finished(self.route, as_of=as_of)
        if session is None:
            return None
        # Preserve the keyboard of a newer session if one has already been started.
        current = self.journal.get(self.route, as_of=as_of)
        return AssistantReply(await self.report(session, as_of=as_of), self._keyboard(current))

    async def report(self, session: Session | None, *, as_of: float) -> str:
        if session is None or session.started_at is None or session.ends_at is None or session.budget is None:
            return "Запусти сессию через /start. Отчёт появится после её начала."
        status = "Сессия завершена" if session.phase == "ended" else "Сессия активна"
        sent = self.count_sent(self.route, session.id)
        venue = session.venue
        if venue is None:
            return "Площадка этой сессии неизвестна. Запусти новую сессию через /start."
        label = venue_name(venue)
        header = f"📊 {status} · {label} · №{session.id}\nБюджет {session.budget:f} USDT · Получено сигналов {sent}."
        if self.position_report is not None and (positions := self.position_report(session)):
            header += f"\n{positions}"
        reader = self.fills.get(venue)
        if reader is None:
            if venue in self.read_venues:
                return f"{header}\nPnL по карточкам появляется после подтверждения ордера в Telegram."
            return f"{header}\nФактический PnL недоступен. Для него подключи чтение исполнений {label}."
        try:
            result = await reader.report(start=session.started_at, end=min(as_of, session.ends_at))
        except FillHistoryUnavailable:
            return f"{header}\nИстория {label} сейчас недоступна. Повтори /pnl позже."

        lines = [header, f"Спотовые исполнения {label} за время сессии."]
        if result.closed_fills:
            percent = result.realized / session.budget * Decimal(100)
            label = "PnL сопоставленных сделок" if result.excluded else "Реализованный PnL с комиссиями"
            lines.append(f"{label} {result.realized:+.4f} USDT ({percent:+.2f}% от бюджета).")
            lines.append(f"Сопоставлено продаж {result.closed_fills}.")
        elif not any(quote.closed_fills for quote in result.other_quotes):
            lines.append("Продаж с подтверждённым входом в этой сессии пока нет.")
        if result.open_cost:
            lines.append(f"Себестоимость непроданных покупок {result.open_cost:.4f} USDT.")
        for quote in result.other_quotes:
            if quote.closed_fills:
                lines.append(f"PnL с комиссиями {quote.realized:+.8f} {quote.currency} · продаж {quote.closed_fills}.")
            if quote.open_cost:
                lines.append(f"Себестоимость открытых покупок {quote.open_cost:.8f} {quote.currency}.")
        if result.excluded:
            pairs = ", ".join(result.excluded[:8])
            lines.append(f"Итог частичный. Исключено пар {len(result.excluded)} ({pairs}).")
        return "\n".join(lines)

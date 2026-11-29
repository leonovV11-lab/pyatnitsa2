"""Compose owner-only Telegram session prompts and fill-based reports."""

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

from telegram import ReplyKeyboardMarkup

from live_session import CUSTOM_TIME_BUTTON, Session, SessionJournal
from live_session_pnl import FillHistoryUnavailable, OkxFills

_SESSION_KEYS = {
    "duration": (("30м", "1ч", "2ч"), (CUSTOM_TIME_BUTTON, "/stop")),
    "active": (("/status", "/pnl"), ("/stop",)),
    "ended": (("/start", "/pnl"),),
}


@dataclass(frozen=True)
class AssistantReply:
    text: str
    keyboard: ReplyKeyboardMarkup
    wake: bool = False


def _keyboard(session: Session | None) -> ReplyKeyboardMarkup:
    phase = session.phase if session is not None else ""
    return ReplyKeyboardMarkup(_SESSION_KEYS.get(phase, (("/start", "/help"),)), resize_keyboard=True)


class SessionAssistant:
    def __init__(self, journal: SessionJournal, route: str, fills: OkxFills | None,
                 count_sent: Callable[[str, int], int]):
        self.journal = journal
        self.route = route
        self.fills = fills
        self.count_sent = count_sent

    async def handle(self, update_id: int, text: str, *, as_of: float) -> AssistantReply | None:
        command = text.strip().partition(" ")[0].casefold()
        if command == "/pnl":
            session = self.journal.get(self.route, as_of=as_of)
            return AssistantReply(await self.report(session, as_of=as_of), _keyboard(session))
        reply = self.journal.handle(self.route, update_id, text, as_of=as_of)
        if reply is None:
            return None
        body = reply.text
        if reply.event == "started":
            body = f"🟢 {body}\nКак появится подходящая ситуация, пришлю карточку с графиком."
        elif reply.event == "stopped" and reply.session is not None and reply.session.started_at is not None:
            body = await self.report(reply.session, as_of=as_of)
        elif command == "/help":
            body += "\n/pnl — отчёт по исполненным сделкам за сессию."
        return AssistantReply(body, _keyboard(reply.session), wake=reply.event is not None)

    async def finished(self, *, as_of: float) -> AssistantReply | None:
        session = self.journal.claim_finished(self.route, as_of=as_of)
        if session is None:
            return None
        # Preserve the keyboard of a newer session if one has already been started.
        current = self.journal.get(self.route, as_of=as_of)
        return AssistantReply(await self.report(session, as_of=as_of), _keyboard(current))

    async def report(self, session: Session | None, *, as_of: float) -> str:
        if session is None or session.started_at is None or session.ends_at is None or session.budget is None:
            return "Запусти сессию через /start. Отчёт появится после её начала."
        status = "Сессия завершена" if session.phase == "ended" else "Сессия активна"
        sent = self.count_sent(self.route, session.id)
        header = f"📊 {status}\nБюджет {session.budget:f} USDT · Получено сигналов {sent}."
        if self.fills is None:
            return f"{header}\nФактический PnL недоступен. Для него подключи чтение исполнений OKX."
        try:
            result = await self.fills.report(start=session.started_at, end=min(as_of, session.ends_at))
        except FillHistoryUnavailable:
            return f"{header}\nИстория OKX сейчас недоступна. Повтори /pnl позже."

        lines = [header, "Спотовые исполнения OKX за время сессии."]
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

"""Compose owner-only Telegram session prompts and fill-based reports."""

import asyncio
import time
from collections.abc import Awaitable, Callable, Collection, Mapping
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
    WALLET_IMPORT_BUTTON,
    Session,
    SessionJournal,
    normalize_venue,
    search_status,
    session_scan_phase,
    venue_name,
)
from live_session_pnl import FillHistoryUnavailable, SessionPnl
from live_venue_readers import ReadPermissionRequired, WalletSnapshot
from market import SUPPORTED_EXCHANGES, MarketError
from news_journal import emit

LoadVenue = Callable[[str], Awaitable[str | None]]

_SESSION_KEYS = {
    "balance": (("/stop",),),
    "budget": (("/stop",),),
    "duration": (("30м", "1ч", "2ч"), (CUSTOM_TIME_BUTTON, "/stop")),
    "holdings": ((HOLDINGS_NONE_BUTTON, HOLDINGS_SKIP_BUTTON), ("/stop",)),
    "confirm": ((START_BUTTON, EDIT_BUTTON), ("/stop",)),
    "active": (("/status", "/pnl", "/week"), ("/day", "/12h", "/stop"), ("/radar", "/watch")),
    "ended": (("/start", "/pnl", "/week"), ("/day", "/12h")),
}


class FillReader(Protocol):
    async def report(self, *, start: float, end: float) -> SessionPnl: ...


class WindowReport(Protocol):
    def __call__(self, session: Session, *, as_of: float) -> str: ...


class WalletReader(Protocol):
    async def wallet(self) -> WalletSnapshot: ...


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
        delivery_counts: Callable[[str, int], dict[str, int]] | None = None,
        window_report: WindowReport | None = None,
        load_venue: LoadVenue | None = None,
        wallet_readers: Mapping[str, WalletReader] | None = None,
    ):
        self.journal = journal
        self.route = route
        self.fills: Mapping[str, FillReader] = (
            fills if isinstance(fills, Mapping) else ({"okx": fills} if fills is not None else {})
        )
        self.count_sent = count_sent
        self.delivery_counts = delivery_counts
        self.position_report = position_report
        self.window_report = window_report
        self.wallet_readers = wallet_readers or {}
        self.read_venues = set(read_venues) | self.fills.keys() | self.wallet_readers.keys()
        self.load_venue = load_venue

    def _keyboard(
        self, session: Session | None, *, venues: tuple[str, ...] = (), edit: bool = False,
    ) -> ReplyKeyboardMarkup:
        phase = session.phase if session is not None else ""
        if phase == "venue":
            names = venues or tuple(venue_name(venue) for venue in self.journal.venues)
            keys = tuple(names[i:i + 3] for i in range(0, len(names), 3)) + (("/stop",),)
        elif edit:
            keys = (EDIT_FIELDS[:3], EDIT_FIELDS[3:], ("/status", "/stop"))
        else:
            keys = _SESSION_KEYS.get(phase, (("/start", "/help"),))
            if session is not None and session.venue in self.wallet_readers:
                if phase in {"balance", "holdings"}:
                    keys = ((WALLET_IMPORT_BUTTON,), *keys)
                elif phase in {"active", "ended"}:
                    keys = (*keys, ("/balance",))
        return ReplyKeyboardMarkup(keys, resize_keyboard=True)

    async def _wallet(self, venue: str) -> tuple[WalletSnapshot | None, str]:
        name = venue_name(venue)
        reader = self.wallet_readers.get(venue)
        if reader is None:
            return None, f"Чтение торгового счёта {name} ещё не подключено."
        try:
            async with asyncio.timeout(9):
                snapshot = await reader.wallet()
        except ReadPermissionRequired:
            return None, f"Для чтения счёта {name} нужен API-ключ только с разрешением Read."
        except (FillHistoryUnavailable, TimeoutError):
            return None, f"Торговый счёт {name} сейчас недоступен. Повтори /balance позже."
        lines = [
            f"💼 Торговый счёт {name} · свободно {snapshot.available_usdt:f} USDT.",
            f"Остатки · {self._wallet_assets(snapshot.holdings)}.",
        ]
        if venue == "okx":
            funding = snapshot.funding_holdings
            if funding is None:
                lines.append("Кошелёк пополнения OKX сейчас недоступен.")
            else:
                lines.append(f"Кошелёк пополнения OKX · {self._wallet_assets(funding)}.")
        return snapshot, "\n".join(lines)

    @staticmethod
    def _wallet_assets(holdings: tuple[tuple[str, Decimal], ...]) -> str:
        assets = ", ".join(f"{asset} {amount:f}" for asset, amount in holdings[:16])
        extra = len(holdings) - 16
        if extra > 0:
            assets += f" и ещё {extra}"
        return assets or "положительных остатков нет"

    def _wallet_target(self, draft: Session, text: str, command: str) -> str | None:
        if draft.phase in {"active", "ended"}:
            return None
        if command == "/start" or text.strip().casefold() == WALLET_IMPORT_BUTTON.casefold():
            return draft.venue if draft.phase in {"balance", "holdings"} else None
        chosen = normalize_venue(text.partition(",")[0])
        if chosen in self.journal.venues and (chosen != draft.venue or draft.phase == "balance"):
            return chosen
        return None

    def _deliveries(self, session: Session) -> str:
        if self.delivery_counts is None:
            return f"Telegram принял {self.count_sent(self.route, session.id)} карточек."
        count = self.delivery_counts(self.route, session.id)
        return (
            f"Карточки · создано {count['created']}, Telegram принял {count['sent']}, "
            f"в очереди {count['pending']}, истекло до отправки {count['expired']}, "
            f"не подтверждено {count['unconfirmed']}, отклонено {count.get('rejected', 0)}, "
            f"пропущено по другим причинам {count.get('skipped', 0)}."
        )

    async def handle(
        self, update_id: int, text: str, *, as_of: float, expected_session_id: int | None = None,
    ) -> AssistantReply | None:
        command, _, argument = text.strip().partition(" ")
        command = command.casefold()
        draft = self.journal.get(self.route, as_of=as_of)
        if command == "/balance":
            venue = draft.venue if draft is not None else None
            if argument.strip():
                venue = normalize_venue(argument)
                if venue not in self.journal.venues and venue not in self.wallet_readers:
                    return AssistantReply("Проверь название биржи. Например, /balance OKX.", self._keyboard(draft))
            elif venue is None and len(self.wallet_readers) == 1:
                venue = next(iter(self.wallet_readers))
            if venue is None:
                return AssistantReply("Укажи биржу. Например, /balance OKX.", self._keyboard(draft))
            _, body = await self._wallet(venue)
            return AssistantReply(body, self._keyboard(draft))
        if command in {"/pnl", "/12h"}:
            argument = argument.strip()
            if argument and not (argument.isascii() and argument.isdecimal() and len(argument) <= 18):
                return AssistantReply(f"Укажи номер сессии, например {command} 12.", self._keyboard(draft))
            session = self.journal.reportable(self.route, as_of=as_of, session_id=int(argument) if argument else None)
            if command == "/pnl":
                body = await self.report(session, as_of=as_of)
            elif session is None:
                body = "Запусти сессию через /start. Отчёт появится после её начала."
            elif self.window_report is None:
                body = "Отчёт за 12 часов сейчас недоступен."
            else:
                body = self.window_report(session, as_of=as_of)
            return AssistantReply(body, self._keyboard(draft))

        if self.load_venue is not None and not command.startswith("/"):
            selection, separator, settings = text.strip().partition(",")
            if draft is not None and draft.phase == "venue":
                venue = normalize_venue(selection)
            elif (draft is not None and draft.phase == "confirm" and command == START_BUTTON.casefold()
                  and draft.venue not in self.journal.venues):
                venue = draft.venue
            else:
                venue = None
            if venue and venue not in self.journal.venues:
                started = time.monotonic()
                try:
                    confirmed = await self.load_venue(venue)
                except MarketError:
                    return AssistantReply(
                        "Биржа не прошла проверку публичных спотовых данных. "
                        "Попробуй ещё раз или выбери другую площадку.", self._keyboard(draft),
                    )
                if confirmed is None:
                    return AssistantReply(
                        "Не распознал название биржи. Введи название или выбери площадку с клавиатуры.",
                        self._keyboard(draft),
                    )
                self.journal.enable_venue(confirmed)
                if draft is not None and draft.phase == "venue":
                    text = f"{confirmed}{separator}{settings}"
                else:
                    as_of += time.monotonic() - started
        wallet = None
        wallet_text = ""
        manual_import = text.strip().casefold() == WALLET_IMPORT_BUTTON.casefold()
        venue = self._wallet_target(draft, text, command) if draft is not None else None
        if draft is not None and venue is not None and (venue in self.wallet_readers or manual_import):
            snapshot, wallet_text = await self._wallet(venue)
            wallet = draft, snapshot
            if snapshot is None:
                wallet_text += "\nМожно продолжить с ручным вводом."
                if manual_import:
                    text = "/status"
        elif manual_import:
            text = "/status"
        reply = self.journal.handle(
            self.route, update_id, text, as_of=as_of, wallet=wallet, expected_session_id=expected_session_id,
        )
        if reply is None:
            return None
        before, after = session_scan_phase(draft), session_scan_phase(reply.session)
        if before != after:
            emit({"type": "session_transition", "before": before, "after": after})
        body = reply.text
        if reply.wallet_checked:
            body = f"{wallet_text}\n{body}"
        elif manual_import and wallet is None:
            body += "\nТекущие остатки доступны по /balance."
        if (
            command == "/start" and reply.session is not None
            and reply.session.phase not in {"active", "ended"}
        ):
            body += "\nПоиск сигналов начнётся после подтверждения кнопкой «Начать»."
        if command == "/status":
            body = f"{search_status(reply.session)}\n{body}"
            if after == "active" and reply.session is not None:
                body += "\n" + self._deliveries(reply.session) + "\n/watch — отбор, отказы и наблюдения. /radar — обзор котировок."
                if reply.session.venue in self.read_venues:
                    body += "\nRead настроен. Доступ и допустимый объём проверю по кнопке «Проверить вход сейчас»."
        if reply.event == "started":
            body = (f"🟢 {body}\nПроверяю рынок. Пришлю карточку с графиком только при положительной истории "
                    "сопоставимых исполнений. /radar — текущий обзор котировок. /watch — причины отбора.")
        elif reply.event == "stopped" and reply.session is not None and reply.session.started_at is not None:
            body = await self.report(reply.session, as_of=as_of)
        elif command == "/help":
            body += "\n/watch — наблюдения, причины отказов и оценка последующих цен."
            body += "\n/pnl — исполнения за сессию, включая сделки вне карточек. /pnl 12 — сессия №12."
            body += "\n/12h — первые 12 часов сессии. /12h 12 — за сессию №12."
            body += "\n/balance — остатки на торговом счёте. /balance OKX — выбор биржи."
        if self.load_venue is not None and reply.session is not None and reply.session.phase == "venue":
            body += "\nМожешь ввести название другой биржи. Сначала проверю её публичные данные."
        if (
            reply.session is not None and reply.session.venue is not None
            and reply.session.phase in {"confirm", "active"} and reply.session.venue not in self.read_venues
        ):
            if reply.session.venue in SUPPORTED_EXCHANGES:
                body += "\nНаблюдения доступны в /watch. Для сверки исполнений и расчёта объёма нужен Read биржи."
            else:
                body += "\nНа этой бирже доступны публичные наблюдения в /watch. Сверка сделок пока недоступна."
        return AssistantReply(
            body, self._keyboard(reply.session, venues=reply.venue_options, edit=reply.edit_options),
            wake=reply.event is not None,
        )

    async def finished(self, *, as_of: float) -> AssistantReply | None:
        session = self.journal.claim_finished(self.route, as_of=as_of)
        if session is None:
            return None
        emit({"type": "session_transition", "before": "active", "after": "expired"})
        # Preserve the keyboard of a newer session if one has already been started.
        current = self.journal.get(self.route, as_of=as_of)
        return AssistantReply(await self.report(session, as_of=as_of), self._keyboard(current))

    async def report(self, session: Session | None, *, as_of: float) -> str:
        if session is None or session.started_at is None or session.ends_at is None or session.budget is None:
            return "Запусти сессию через /start. Отчёт появится после её начала."
        status = "Сессия завершена" if session.phase == "ended" else "Сессия активна"
        venue = session.venue
        if venue is None:
            return "Площадка этой сессии неизвестна. Запусти новую сессию через /start."
        label = venue_name(venue)
        header = f"📊 {status} · {label} · №{session.id}\nБюджет {session.budget:f} USDT.\n{self._deliveries(session)}"
        if self.position_report is not None and (positions := self.position_report(session)):
            header += f"\n{positions}"
        reader = self.fills.get(venue)
        if reader is None:
            if venue in self.read_venues:
                return f"{header}\nPnL по карточкам появляется после подтверждения ордера в Telegram."
            if venue not in SUPPORTED_EXCHANGES:
                return f"{header}\nБиржа подключена для публичных данных. Фактический PnL недоступен."
            return f"{header}\nФактический PnL недоступен. Для него подключи чтение исполнений {label}."
        try:
            result = await reader.report(start=session.started_at, end=min(as_of, session.ends_at))
        except FillHistoryUnavailable:
            return f"{header}\nИстория {label} сейчас недоступна. Повтори /pnl позже."

        lines = [
            header, f"Спотовые исполнения {label} за время сессии, включая сделки вне карточек.",
            "Изменение цены открытых позиций в этот PnL не входит. По карточкам за день МСК — /day.",
        ]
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

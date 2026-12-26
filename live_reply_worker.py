"""Receive commands and manual execution confirmations from the Telegram owner."""

import asyncio
import re
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from sqlite3 import Connection, OperationalError
from time import monotonic
from typing import Protocol

from telegram import (
    Bot,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    ReplyKeyboardMarkup,
    ReplyParameters,
    Update,
)
from telegram.constants import ChatType
from telegram.error import (
    BadRequest,
    Conflict,
    Forbidden,
    InvalidToken,
    NetworkError,
    RetryAfter,
    TelegramError,
)

from live_market_radar import MarketRadar
from live_position_ops import PositionOperations, PositionReply
from live_session import Session, moscow_week_start
from live_session_assistant import SessionAssistant
from live_telegram import (
    TIMEOUTS,
    _message_result,
    parse_chat_id,
    parse_reply_callback,
    reply_markup,
)
from live_trade_notices import TradeNotices
from news_journal import emit
from paper_arena_telegram import arena_owner_reply
from weekly_goal import WEEKLY_CONTINUATION_PERCENT, WEEKLY_PROMPT_TAG

_POLL_TIMEOUT = 20
_POLL_TYPES = (Update.CALLBACK_QUERY, Update.MESSAGE)
# Bind controls to this version even if the goal returns to a previously used percentage.
_WEEKLY_GOAL_CALLBACK = re.compile(
    r"wgoal:(continue|stop):([1-9][0-9]{0,18}):([0-9]{1,12}):" + re.escape(WEEKLY_PROMPT_TAG)
)
_TECHNICAL_COMMANDS = {
    "/start": "Пятница 2 на связи. /status — режим работы, /help — список команд.",
    "/help": "/start — проверить связь.\n/status — посмотреть режим работы.\n"
             "/arena_paper [BTC] — бумажный разбор.\n/help — список команд.",
    "/status": "Пятница 2 на связи. Режим технических сигналов. Карточка придёт при подходящей новости и котировке.",
}
_ACTION_RESULTS = {
    "entered": "Ручной вход отмечен.",
    "skipped": "Карточка пропущена.",
    "closed": "Ручное закрытие отмечено.",
    "unchanged": "Ответ уже учтён.",
    "invalid": "Эта карточка не найдена или больше недоступна.",
}


class ReplySlots(Protocol):
    def respond(self, signal_id: str, action: str, *, route: str, message_id: int) -> str: ...

    def state(self, signal_id: str, *, route: str) -> str | None: ...

    def skip_pending(self, route: str) -> str: ...


def _log(status: str) -> None:
    emit({"type": "telegram_reply", "status": status})


def _private_owner(chat, user, chat_id: int) -> bool:
    actual_chat_id, actual_user_id = getattr(chat, "id", None), getattr(user, "id", None)
    return (
        type(actual_chat_id) is int
        and type(actual_user_id) is int
        and actual_chat_id == actual_user_id == chat_id
        and getattr(chat, "type", None) == ChatType.PRIVATE
    )


def _retry_seconds(error: RetryAfter) -> float:
    delay = error.retry_after
    return max(1.0, delay.total_seconds() if isinstance(delay, timedelta) else delay)


async def check_reply_transport(bot: Bot) -> str:
    """Refuse to start polling over an existing webhook."""
    try:
        info = await bot.get_webhook_info(**TIMEOUTS)
    except InvalidToken:
        return "token_invalid"
    except (TelegramError, OSError):
        return "telegram_unavailable"
    if not isinstance(info.url, str):
        return "telegram_unavailable"
    return "webhook_configured" if info.url else "ready"


async def _answer(bot: Bot, query_id: str, text: str) -> None:
    try:
        await bot.answer_callback_query(callback_query_id=query_id, text=text, **TIMEOUTS)
    except (TelegramError, OSError):
        _log("acknowledgment_unavailable")


async def _send_owner_text(
    bot: Bot, chat_id: int, text: str, *, keyboard: ReplyKeyboardMarkup | InlineKeyboardMarkup | None = None,
    reply_to: int | None = None,
) -> bool:
    status, _ = await _send_confirmed(bot, chat_id, text, keyboard=keyboard, reply_to=reply_to)
    if status != "sent":
        _log("acknowledgment_unavailable")
    return status == "sent"


async def _edit_buttons(bot: Bot, chat_id: int, message_id: int, signal_id: str, state: str | None) -> None:
    markup = reply_markup(signal_id, state)
    for attempt in range(2):
        try:
            await bot.edit_message_reply_markup(
                chat_id=chat_id, message_id=message_id, reply_markup=markup, **TIMEOUTS,
            )
            return
        except BadRequest as error:
            if str(error).casefold().startswith("message is not modified"):
                return
            break
        except RetryAfter as error:
            wait = _retry_seconds(error)
            if wait > 2:
                break
        except (NetworkError, OSError):
            wait = 0.25
        except TelegramError:
            break
        if not attempt:
            await asyncio.sleep(wait)
    _log("reply_markup_unavailable")


async def _callback(bot: Bot, query, chat_id: int, route: str, slots: ReplySlots,
                    wake: asyncio.Event, edit_lock: asyncio.Lock) -> None:
    message = query.message
    if message is None or not _private_owner(message.chat, query.from_user, chat_id):
        return
    identity = parse_reply_callback(query.data)
    message_id = message.message_id
    if identity is None or type(message_id) is not int or message_id <= 0:
        return

    signal_id, action = identity
    async with edit_lock:
        result = slots.respond(signal_id, action, route=route, message_id=message_id)
        if result in {"entered", "skipped", "closed"}:
            wake.set()
        if result in {"entered", "skipped", "closed", "unchanged"}:
            response_state = slots.state(signal_id, route=route)
            await _edit_buttons(bot, chat_id, message_id, signal_id, response_state)
    status = result if result in _ACTION_RESULTS else "invalid"
    _log(status)
    await _answer(bot, query.id, _ACTION_RESULTS[status])


async def _skip_pending(bot: Bot, chat_id: int, route: str, slots: ReplySlots, wake: asyncio.Event) -> None:
    if slots.skip_pending(route) == "skipped":
        wake.set()
        status, text = "pending_skipped", "Неподтверждённая доставка пропущена."
    else:
        status, text = "no_pending_delivery", "Нет неподтверждённой доставки для пропуска."
    _log(status)
    await _send_owner_text(bot, chat_id, text)


async def _weekly_goal_callback(
    bot: Bot, query, update_id: int, chat_id: int, wake: asyncio.Event, assistant: SessionAssistant | None,
) -> None:
    match = _WEEKLY_GOAL_CALLBACK.fullmatch(query.data)
    now = time.time()
    week = moscow_week_start(now)
    if assistant is None or match is None or int(match[3]) != week:
        await _answer(bot, query.id, "Этот выбор больше недоступен.")
        return
    action, raw_session_id, _ = match.groups()
    session_id = int(raw_session_id)
    journal, route = assistant.journal, assistant.route
    with closing(journal.connect()) as db:
        session = journal.active(route, as_of=now, db=db)
        reached = (
            session is not None and session.id == session_id and session.venue is not None
            and journal.weekly_target_level(db, route, session.venue, week_start=week) >= WEEKLY_CONTINUATION_PERCENT
        )
    if session is None or session.id != session_id:
        await _answer(bot, query.id, "Этот выбор относится к другой сессии.")
        return
    if not reached:
        await _answer(bot, query.id, "Достижение недельной цели не подтверждено.")
        return
    if action == "continue":
        await _answer(bot, query.id, "Продолжаю искать сигналы.")
        return

    await _answer(bot, query.id, "Сверяю сессию.")
    now = time.time()
    if moscow_week_start(now) != week:
        await _send_owner_text(bot, chat_id, "Началась новая неделя. Сессия не остановлена.")
        return
    reply = await assistant.handle(update_id, "/stop", as_of=now, expected_session_id=session_id)
    if reply is not None:
        if reply.wake:
            wake.set()
        if await _send_owner_text(bot, chat_id, reply.text, keyboard=reply.keyboard):
            _log("command_replied")


def _choices_keyboard(choices: tuple[tuple[str, str], ...]) -> InlineKeyboardMarkup | None:
    return InlineKeyboardMarkup([[InlineKeyboardButton(label, callback_data=data)]
                                 for label, data in choices]) if choices else None


async def _send_confirmed(bot: Bot, chat_id: int, text: str, *, keyboard=None,
                          reply_to: int | None = None) -> tuple[str, int]:
    try:
        message = await bot.send_message(
            chat_id=chat_id, text=text, allow_paid_broadcast=False, reply_markup=keyboard,
            reply_parameters=ReplyParameters(reply_to, allow_sending_without_reply=True) if reply_to else None,
            **TIMEOUTS,
        )
    except RetryAfter as error:
        return "rate_limited", int(_retry_seconds(error)) + 1
    except (BadRequest, Forbidden, InvalidToken):
        return "rejected", 1
    except (OSError, TelegramError):
        return "unconfirmed", 1
    return _message_result(message, chat_id).status, 1


async def run_radar_notices(bot: Bot, chat_id: int, radar: MarketRadar, current, update: asyncio.Event) -> None:
    """Optional owner-only readout. No trading keyboard, slots, retries or PnL."""
    while True:
        try:
            async with asyncio.timeout(radar.notice_delay()):
                await update.wait()
        except TimeoutError:
            pass
        update.clear()
        try:
            active = current()
            if active is None:
                continue
            key = active[0], active[1].exchange
            text = radar.notice(*key)
            if text is None:
                continue
            subscription = radar.subscription_version
            result, seconds = await _send_confirmed(bot, chat_id, text)
            if subscription == radar.subscription_version and radar.following(*key):
                if result == "rate_limited":
                    radar.defer(seconds)
                elif result == "rejected":
                    radar.follow(*key, False)
            _log("radar_" + result)
        except Exception:  # noqa: BLE001 - optional bulletins must not stop owner commands or the scanner
            _log("radar_unavailable")


def _obsolete_target(identity: str, *, as_of: float) -> bool:
    if identity.startswith("daily-target:"):
        return True
    if not identity.startswith("weekly-target:"):
        return False
    fields = identity.split(":", 3)
    return len(fields) != 4 or fields[2:] != [str(int(moscow_week_start(as_of))), WEEKLY_PROMPT_TAG]


async def run_trade_notices(bot: Bot, chat_id: int, assistant: SessionAssistant, notices: TradeNotices) -> None:
    route = assistant.route

    def enqueue(db: Connection, session: Session) -> None:
        notices.enqueue(route, f"session:{session.id}:end", {"session_id": session.id},
                        as_of=time.time(), db=db)

    while True:
        try:
            if assistant.journal.claim_finished(route, as_of=time.time(), enqueue=enqueue) is not None:
                emit({"type": "session_transition", "before": "active", "after": "expired"})
            notice = notices.claim(route, as_of=time.time())
            if notice is not None:
                now = time.time()
                if _obsolete_target(notice.identity, as_of=now):
                    fields = notice.identity.split(":")
                    if (len(fields) == 4 and fields[0] == "weekly-target"
                            and fields[2] == str(int(moscow_week_start(now))) and fields[3] in ("5", "10")):
                        notices.retire_unsent(route, notice)
                    else:
                        notices.complete(route, notice, "rejected", as_of=now)
                    _log("trade_notice_obsolete_target")
                    continue
                payload = notice.payload
                try:
                    async with asyncio.timeout(15):
                        if session_id := payload.get("session_id"):
                            now = time.time()
                            session = assistant.journal.reportable(route, as_of=now, session_id=session_id)
                            text = await assistant.report(session, as_of=now)
                            keyboard = assistant._keyboard(assistant.journal.get(route, as_of=now))
                        else:
                            text = payload["text"]
                            keyboard = _choices_keyboard(tuple(payload.get("choices", ())))
                except TimeoutError:
                    notices.complete(route, notice, "rate_limited", as_of=time.time(), delay=10)
                else:
                    if not notices.mark_sending(route, notice, as_of=time.time()):
                        continue
                    state, delay = await _send_confirmed(
                        bot, chat_id, text[:4000], keyboard=keyboard, reply_to=payload.get("reply_to"),
                    )
                    notices.complete(route, notice, state, as_of=time.time(), delay=delay)
                    _log(f"trade_notice_{state}")
                continue
        except OperationalError:
            _log("telegram_reply_storage_unavailable")
        await asyncio.sleep(3)


async def _wait_for_polling(bot: Bot, *, allow_webhook_handoff: bool = False) -> bool:
    """Keep the session receiver alive without overriding another Telegram client."""
    while True:
        status = await check_reply_transport(bot)
        emit({"type": "telegram_commands_check", "status": status})
        if status == "ready":
            return True
        if status == "webhook_configured" and allow_webhook_handoff:
            _log("telegram_polling_external_webhook")
            return False
        await asyncio.sleep(15 if status == "telegram_unavailable" else 60)


def _log_response(status: str, received: float, started: float, message_age_ms: int | None = None) -> None:
    emit({
        "type": "telegram_response", "status": status,
        "queue_ms": int((started - received) * 1000),
        "handler_ms": int((monotonic() - started) * 1000),
        "message_age_ms": message_age_ms,
    })


@dataclass
class PollHealth:
    """Monotonic heartbeat, independent of market scans and outgoing traffic."""

    last_success: float | None = None
    stopped: bool = False

    def status(self, now: float) -> str:
        if self.stopped:
            return "stopped"
        if self.last_success is None:
            return "waiting"
        return "ready" if 0 <= now - self.last_success <= 3 * _POLL_TIMEOUT else "stale"

    def finished(self, task: asyncio.Task) -> None:
        self.stopped = True
        if not task.cancelled():
            emit({"type": "telegram_poll_health", "state": "stopped"})


async def run_replies(
    bot: Bot, chat_id: int, route: str, slots: ReplySlots | None, wake: asyncio.Event, *,
    edit_lock: asyncio.Lock | None = None,
    assistant: SessionAssistant | None = None,
    positions: PositionOperations | None = None,
    health: PollHealth | None = None,
) -> None:
    """Poll private owner commands or manual replies without modifying webhook settings."""
    chat_id = parse_chat_id(chat_id)
    lock = edit_lock if edit_lock is not None else asyncio.Lock()
    allowed_updates = (
        _POLL_TYPES if slots is not None or positions is not None or assistant is not None else (Update.MESSAGE,)
    )
    if slots is None and not await _wait_for_polling(
        bot, allow_webhook_handoff=assistant is None and positions is None,
    ):
        return
    offset = None
    delay = 1
    while True:
        try:
            polling = monotonic()
            updates = await bot.get_updates(offset=offset, timeout=_POLL_TIMEOUT, allowed_updates=allowed_updates,
                                            **TIMEOUTS)
        except Conflict:
            _log("telegram_polling_conflict")
            if slots is not None:
                raise RuntimeError("telegram_polling_conflict") from None
            await asyncio.sleep(delay)
            delay = min(delay * 2, 15)
            continue
        except (InvalidToken, Forbidden, BadRequest):
            _log("telegram_polling_rejected")
            if slots is not None:
                raise RuntimeError("telegram_polling_rejected") from None
            await asyncio.sleep(60)
            await _wait_for_polling(bot)
            continue
        except RetryAfter as error:
            _log("telegram_polling_rate_limited")
            await asyncio.sleep(_retry_seconds(error))
            continue
        except (TelegramError, OSError):
            _log("telegram_polling_unavailable")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 15)
            continue

        received = monotonic()
        if health is not None:
            health.last_success = received
        emit({"type": "telegram_poll", "updates": len(updates), "duration_ms": int((received - polling) * 1000)})
        delay = 1
        for update in updates:
            started = monotonic()
            try:
                if update.callback_query is not None and slots is not None:
                    await _callback(bot, update.callback_query, chat_id, route, slots, wake, lock)
                elif (query := update.callback_query) is not None:
                    if query.message is not None and _private_owner(query.message.chat, query.from_user, chat_id):
                        if isinstance(query.data, str) and query.data.startswith(("wgoal:", "goal:")):
                            await _weekly_goal_callback(bot, query, update.update_id, chat_id, wake, assistant)
                        elif positions is not None:
                            await _answer(bot, query.id, "Сверяю данные.")
                            action = await positions.callback(query.data, query.message.message_id)
                            if action:
                                keyboard = _choices_keyboard(action.choices)
                                state, _ = await _send_confirmed(
                                    bot, chat_id, action.text, keyboard=keyboard, reply_to=action.reply_to,
                                )
                                _log_response(state, received, started)
                                if state == "sent":
                                    positions.confirm_shown(action, as_of=time.time())
                                else:
                                    _log(f"position_reply_{state}")
                elif (
                    (message := update.message) is not None
                    and _private_owner(message.chat, message.from_user, chat_id)
                ):
                    arena_text = (message.text or "").strip()
                    arena_command = arena_text.split(maxsplit=1)
                    if arena_command and arena_command[0].casefold() == "/arena_paper":
                        body = await arena_owner_reply(arena_text)
                        if await _send_owner_text(bot, chat_id, body):
                            _log("paper_arena_replied")
                    elif assistant is not None and slots is None and message.text:
                        command = arena_command[0].casefold() if arena_command else ""
                        stamp = getattr(message, "date", None)
                        age = (
                            int(max(0, time.time() - stamp.timestamp()) * 1000)
                            if isinstance(stamp, datetime) and stamp.tzinfo else None
                        )
                        action = None
                        if positions is not None and command in ("/radar_on", "/radar_off"):
                            now = time.time()
                            session = assistant.journal.active(route, as_of=now)
                            if session is None:
                                action = PositionReply("Для обзора рынка начни сессию через /start.")
                            elif (not isinstance(stamp, datetime) or not stamp.tzinfo or session.started_at is None
                                  or session.ends_at is None or not session.started_at <= now < session.ends_at
                                  or not int(session.started_at) <= stamp.timestamp() <= now):
                                # Telegram dates have whole-second precision. Never apply
                                # an earlier session's queued command to this subscription.
                                action = PositionReply("Уведомления не изменены. Повтори команду в текущей сессии.")
                        if positions is not None and action is None:
                            action = await positions.command(message.text)
                        reply = (
                            await assistant.handle(update.update_id, message.text, as_of=time.time())
                            if action is None else None
                        )
                        if action is not None:
                            state, _ = await _send_confirmed(
                                bot, chat_id, action.text, reply_to=action.reply_to,
                                keyboard=_choices_keyboard(action.choices),
                            )
                            _log_response(state, received, started, age)
                        if reply is not None:
                            if reply.wake:
                                wake.set()
                            body = reply.text
                            if command == "/status":
                                body += "\nОпрос Telegram работает."
                                if age is not None:
                                    body += f" Возраст команды при обработке {age / 1000:.1f} с."
                                if positions is not None:
                                    body += "\n" + positions.status()
                            if positions is not None and command == "/help":
                                body += "\n/radar — обзор цен. /radar_on и /radar_off — уведомления об изменениях."
                                body += "\n/positions — открытые позиции. /stats OKX — результат по площадке."
                                body += ("\n/week OKX — чистый итог с понедельника по МСК и прогресс "
                                         f"к недельной цели +{WEEKLY_CONTINUATION_PERCENT}%.")
                                body += "\n/day OKX — закрытия по привязанным карточкам за сегодня по МСК."
                                body += "\n/buy_id ID_карточки ID_ордера и /sell_id — привязка по номеру."
                            if command == "/help":
                                body += "\n/arena_paper [BTC] — автономная арена, историческая проверка."
                            state, _ = await _send_confirmed(bot, chat_id, body, keyboard=reply.keyboard)
                            _log_response(state, received, started, age)
                            if state == "sent":
                                _log("command_replied")
                    elif slots is None:
                        command = (message.text or "").strip().partition(" ")[0].casefold()
                        if (text := _TECHNICAL_COMMANDS.get(command)) and await _send_owner_text(bot, chat_id, text):
                            _log("command_replied")
                    elif message.text == "/skip_pending":
                        await _skip_pending(bot, chat_id, route, slots, wake)
            except OperationalError:
                _log("telegram_reply_storage_unavailable")
                await asyncio.sleep(delay)
                break
            offset = update.update_id + 1

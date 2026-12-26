"""Deliver verified live signals to a configured private Telegram chat."""

import math
import re
import time
import unicodedata
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Literal, TypedDict, TypeGuard
from urllib.parse import urlsplit

from telegram import (
    Bot,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputFile,
    LinkPreviewOptions,
)
from telegram.constants import ChatType
from telegram.error import (
    BadRequest,
    ChatMigrated,
    Forbidden,
    InvalidToken,
    RetryAfter,
    TelegramError,
)

from live_signal_chart import render_signal_chart
from market import SUPPORTED_EXCHANGES

MOSCOW_TIME = timezone(timedelta(hours=3))
MARKET_CHART_SOURCE = "market_chart"
MAX_CHAT_ID = 2 ** 52 - 1
_REPLY_ID = r"[A-Za-z0-9_-]{1,59}"
_REPLY_ACTIONS = {"e": "enter", "s": "skip", "c": "close"}
UPDATE_TEXT = {
    "alert_expired": "ИСТЁК. Срок действия сигнала завершился.",
    "expired": "ИСТЁК. Срок действия сигнала завершился.",
    "source_unavailable": "ОТМЕНЁН. Официальный источник недоступен.",
    "source_revision_changed": "ОТМЕНЁН. Официальный источник изменил публикацию.",
    "source_no_longer_lists_release": "ОТМЕНЁН. Официальный источник удалил публикацию из ленты.",
}


class _Timeouts(TypedDict):
    connect_timeout: float
    read_timeout: float
    write_timeout: float
    pool_timeout: float


class _ReplyMarkup(TypedDict, total=False):
    reply_markup: InlineKeyboardMarkup | None


TIMEOUTS: _Timeouts = {
    "connect_timeout": 2.0,
    "read_timeout": 4.0,
    "write_timeout": 4.0,
    "pool_timeout": 1.0,
}


@dataclass(frozen=True)
class DeliveryResult:
    status: Literal["sent", "rate_limited", "rejected", "unconfirmed"]
    message_id: int | None = None
    retry_after: int | None = None
    reason: str | None = None
    photo: bool = False
    sent_at: float | None = None


def _is_positive_int(value: object) -> TypeGuard[int]:
    return type(value) is int and value > 0


def parse_chat_id(value: object) -> int:
    """Accept only an explicit positive Telegram user/chat ID."""
    if isinstance(value, str):
        digits = value.strip()
        if re.fullmatch(r"[0-9]{1,16}", digits):
            value = int(digits)
    if type(value) is not int or not 0 < value <= MAX_CHAT_ID:
        raise ValueError("Нужен числовой ID личного чата Telegram.")
    return value


def _chat_result(chat, chat_id: int) -> str:
    actual_id = getattr(chat, "id", None)
    if not _is_positive_int(actual_id) or actual_id != chat_id:
        return "chat_mismatch"
    if getattr(chat, "type", None) != ChatType.PRIVATE:
        return "chat_not_private"
    return "ready"


def _delivery_error(error: TelegramError | OSError) -> DeliveryResult:
    if isinstance(error, RetryAfter):
        delay = error.retry_after
        seconds = delay.total_seconds() if isinstance(delay, timedelta) else delay
        return DeliveryResult("rate_limited", retry_after=max(1, math.ceil(seconds)), reason="rate_limited")
    if isinstance(error, InvalidToken):
        return DeliveryResult("rejected", reason="token_invalid")
    if isinstance(error, ChatMigrated):
        return DeliveryResult("rejected", reason="chat_mismatch")
    if isinstance(error, (BadRequest, Forbidden)):
        return DeliveryResult("rejected", reason="telegram_rejected")
    return DeliveryResult("unconfirmed", reason="telegram_unavailable")


async def verify_chat(bot: Bot, chat_id: int) -> str:
    """Verify the destination before the application activates delivery."""
    try:
        chat_id = parse_chat_id(chat_id)
    except ValueError:
        return "chat_id_invalid"
    try:
        chat = await bot.get_chat(chat_id=chat_id, **TIMEOUTS)
    except (TelegramError, OSError) as error:
        return _delivery_error(error).reason or "telegram_unavailable"
    return _chat_result(chat, chat_id)


def _positive(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid number")
    return value


def _cost_rate(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
        raise ValueError("Invalid cost rate")
    return value


def _decimal_text(value: float, significant_digits: int | None = None) -> str:
    digits = str(value) if significant_digits is None else format(value, f".{significant_digits}g")
    return format(Decimal(digits), "f")


def _headline(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Invalid headline")
    clean = "".join(
        " " if unicodedata.category(char) in {"Cc", "Cs"} else char
        for char in value
        if unicodedata.category(char) != "Cf"
    )
    clean = " ".join(clean.split())
    if not clean:
        raise ValueError("Empty headline")
    return clean if len(clean) <= 280 else f"{clean[:279]}…"


def _url(value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > 1_024:
        raise ValueError("Invalid URL length")
    if any(char.isspace() or char in '<>"\\' or unicodedata.category(char).startswith("C") for char in value):
        raise ValueError("Invalid URL characters")
    parsed = urlsplit(value)
    host = parsed.hostname
    if (
        parsed.scheme != "https" or not host or "." not in host
        or re.fullmatch(r"[a-z0-9.-]+", host) is None
        or parsed.username is not None or parsed.password is not None
        or parsed.port not in (None, 443)
    ):
        raise ValueError("Invalid HTTPS URL")
    return value


def _label(value: object, pattern: str) -> str:
    if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
        raise ValueError("Invalid signal label")
    return value


def parse_reply_callback(data: object) -> tuple[str, str] | None:
    """Read the callback identifier and action before validating the stored message."""
    if not isinstance(data, str):
        return None
    match = re.fullmatch(rf"lq:([esc]):({_REPLY_ID})", data)
    if match is None:
        return None
    code, signal_id = match.groups()
    return signal_id, _REPLY_ACTIONS[code]


def reply_markup(signal_id: str, response_state: str | None) -> InlineKeyboardMarkup | None:
    """Make the buttons valid for the current persisted response state."""
    signal_id = _label(signal_id, _REPLY_ID)
    if response_state == "waiting":
        buttons = [
            InlineKeyboardButton("Вошёл", callback_data=f"lq:e:{signal_id}"),
            InlineKeyboardButton("Пропуск", callback_data=f"lq:s:{signal_id}"),
        ]
    elif response_state == "entered":
        buttons = [InlineKeyboardButton("Закрыл", callback_data=f"lq:c:{signal_id}")]
    else:
        return None
    return InlineKeyboardMarkup([buttons])


def _evidence_lines(evidence: object) -> list[str]:
    if not isinstance(evidence, dict):
        return []
    lines = []
    for field, label in (("reaction_pct", "Реакция инструмента"), ("btc_reaction_pct", "Реакция BTC")):
        value = evidence.get(field)
        if not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value):
            lines.append(f"{label}: {value:+.2f}%")
    estimate = evidence.get("execution_expectancy")
    if isinstance(estimate, dict):
        count = estimate.get("executions")
        status = estimate.get("status")
        average = estimate.get("mean_net_pct")
        if (status in ("supported", "weak") and _is_positive_int(count)
                and isinstance(average, (int, float)) and math.isfinite(average)):
            label = "положительная оценка" if status == "supported" else "преимущество не подтверждено"
            lines.append(f"История исполнения · {label} · среднее {average:+.2f}% · сделок {count}.")
        else:
            lines.append("Для оценки преимущества пока мало сопоставимых исполнений.")
    agents = evidence.get("completed_agents")
    if _is_positive_int(agents):
        lines.append(f"Проверку завершили {agents} агентов.")
    return lines


def _render(signal: dict, reason: str | None = None) -> tuple[str, float]:
    technical = signal.get("type") == "technical_setup"
    venue = _label(signal.get("venue"), r"[a-zA-Z0-9_-]{1,32}")
    symbol = _label(signal.get("symbol"), r"[A-Z0-9]{1,24}/[A-Z0-9]{1,24}")
    signal_id = _label(signal.get("id"), r"[A-Za-z0-9_-]{1,64}")
    if signal.get("side") != "buy" or not isinstance(plan := signal.get("plan"), dict):
        raise ValueError("Invalid plan")
    asset, quote_asset = symbol.split("/")
    if quote_asset != plan.get("quote_asset", "USDT") or asset == quote_asset:
        raise ValueError("Invalid quote asset")
    headline = _headline(signal.get("headline"))
    chart_only = technical and signal.get("source") == MARKET_CHART_SOURCE
    source_url = None if chart_only else _url(signal.get("url"))
    expiry = _positive(signal.get("expires_at"))
    local_expiry = datetime.fromtimestamp(expiry, tz=MOSCOW_TIME).strftime("%d.%m.%Y %H:%M:%S")
    entry, stop, tp1, tp2 = (_positive(plan.get(key)) for key in ("price", "stop", "tp1", "tp2"))
    if not stop < entry < tp1 <= tp2:
        raise ValueError("Invalid price order")
    market_label = f"{symbol} · {venue.upper()}"
    if technical:
        label = "По графику" if chart_only else "Технический сигнал"
        market_label = f"{label} · {market_label}"
    if reason is None:
        title = market_label if technical else f"Покупка на споте · {market_label}"
        lines = [f"Пятница 2 · {title}", f"Действует до {local_expiry} МСК."]
    else:
        status = UPDATE_TEXT.get(reason, "ОТМЕНЁН. Сигнал больше не действует.")
        lines = [
            f"Пятница 2 · {market_label}",
            f"Статус: {status}",
            "Историческая котировка и параметры на момент публикации.",
        ]
    lines += ["", f"Вход по снимку рынка: {_decimal_text(entry)} {quote_asset}"]
    if technical or "entry_min" in plan or "entry_max" in plan:
        entry_min = _positive(plan.get("entry_min"))
        entry_max = _positive(plan.get("entry_max"))
        fixed_technical = technical and plan.get("entry_headroom") is not True
        if not entry_min <= entry <= entry_max <= tp1 or (fixed_technical and entry_max != entry):
            raise ValueError("Invalid entry range")
        lines.append(f"Диапазон входа: {_decimal_text(entry_min)}–{_decimal_text(entry_max)} {quote_asset}")
    lines += [
        f"Стоп: {_decimal_text(stop)} {quote_asset}",
        f"Цель 1: {_decimal_text(tp1)} {quote_asset} · Цель 2: {_decimal_text(tp2)} {quote_asset}",
    ]
    if technical:
        stressed_ratio = _positive(plan.get("stressed_ratio"))
        fee_rate = _cost_rate(plan.get("fee_rate"))
        extra_cost = _cost_rate(plan.get("extra_cost_per_side"))
        if fee_rate + extra_cost >= 1:
            raise ValueError("Invalid combined cost rate")
        quote_stamp = datetime.fromtimestamp(_positive(plan.get("quote_observed_at")), tz=MOSCOW_TIME)
        lines += [
            f"Снимок стакана в {quote_stamp:%H:%M:%S} МСК.",
            f"В расчёте комиссия {fee_rate:.2%} и запас на издержки {extra_cost:.2%} на сторону.",
            f"При обеих целях с повышенными издержками · {_decimal_text(stressed_ratio, 4)} R",
            "Стоп и цели описывают расчётный сценарий.",
        ]
        if signal.get("session_id") is not None and reason is None:
            lines += [
                "Сделки вручную. Стоп на бирже не выставлен.",
                "«Проверить вход сейчас» сверяет цену. " + (
                    "Объём доступен только после проверки счёта через Read."
                    if _supports_read(signal) else "Объём по счёту недоступен. Использую публичные данные."
                ),
            ]
        else:
            lines.append("Объём позиции и фактическая доходность требуют данных о портфеле и исполнениях.")
        if signal.get("session_id") is not None:
            cost = fee_rate + extra_cost
            stop_pct, tp1_pct, tp2_pct = [
                (level * (1 - cost) / (entry * (1 + cost)) - 1) * 100
                for level in (stop, tp1, tp2)
            ]
            lines.append(f"Сценарий от суммы входа · стоп {stop_pct:+.2f}% · цели {tp1_pct:+.2f}% / {tp2_pct:+.2f}%.")
    else:
        qty, loss, reward, ratio = (_positive(plan.get(key)) for key in ("qty", "loss", "reward", "ratio"))
        stress = _positive(plan.get("stressed_loss_usdt", loss))
        if stress < loss:
            raise ValueError("Invalid stressed risk")
        lines += [
            f"Объём: {_decimal_text(qty)} {asset}",
            f"Риск по плану: {_decimal_text(loss, 6)} USDT · При росте издержек: {_decimal_text(stress, 6)} USDT",
            f"Расчёт при обеих целях: {_decimal_text(reward, 6)} USDT · {_decimal_text(ratio, 4)} R",
        ]
        if "stressed_ratio" in plan or "stressed_reward_usdt" in plan:
            stressed_ratio = _positive(plan.get("stressed_ratio"))
            stressed_reward = _positive(plan.get("stressed_reward_usdt"))
            lines.append(
                f"При обеих целях с повышенными издержками · {_decimal_text(stressed_reward, 6)} USDT"
                f" · {_decimal_text(stressed_ratio, 4)} R"
            )
    if evidence := _evidence_lines(signal.get("evidence")):
        lines += ["", *evidence]
    if reason is None:
        lines += [
            "",
            "Если цена изменилась или срок истёк, котировка историческая и сигнал устарел.",
        ]
    else:
        lines += ["", f"Срок действия сигнала: до {local_expiry} МСК."]
    if not technical and signal.get("reply_required") is True:
        lines += ["", "«Вошёл» подтверждает уже совершённый вручную вход. Кнопки не продлевают срок сигнала."]
    lines += ["", headline]
    if source_url is not None:
        lines.append(source_url)
    lines += ["", f"Пятница 2 · ID {signal_id}"]
    text = "\n".join(lines)
    if len(text.encode("utf-16-le")) // 2 > 4_096:
        raise ValueError("Signal too long")
    return text, expiry


def _message_result(message, chat_id: int, expected_id: int | None = None) -> DeliveryResult:
    message_id = getattr(message, "message_id", None)
    if (
        _chat_result(getattr(message, "chat", None), chat_id) == "ready"
        and _is_positive_int(message_id)
        and (expected_id is None or message_id == expected_id)
    ):
        date = getattr(message, "date", None)
        stamp = date.timestamp() if expected_id is None and isinstance(date, datetime) and date.tzinfo else None
        return DeliveryResult("sent", message_id=message_id, sent_at=stamp)
    return DeliveryResult("unconfirmed", reason="invalid_reply")


def _photo_caption(text: str) -> str:
    encoded = text.encode("utf-16-le")
    if len(encoded) <= 2048:
        return text
    return encoded[:2044].decode("utf-16-le", errors="ignore").rsplit("\n", 1)[0] + "\n…"


def _supports_read(signal: dict) -> bool:
    return signal.get("venue") in SUPPORTED_EXCHANGES and signal.get("_read_configured") is not False


def _setup_buttons(signal: dict, caption: str, *, closed: bool = False) -> InlineKeyboardMarkup | None:
    rows = []
    if signal.get("url") and signal["url"] not in caption:
        rows.append([InlineKeyboardButton("Источник новости", url=signal["url"])])
    if type(signal.get("session_id")) is int and re.fullmatch(r"[a-f0-9]{32}", signal["id"]):
        identity = signal["id"]
        if not closed:
            rows.append([InlineKeyboardButton("Проверить вход сейчас", callback_data=f"ps:r:{identity}")])
        if _supports_read(signal):
            rows.append([InlineKeyboardButton("Привязать покупку", callback_data=f"ps:b:{identity}"),
                         InlineKeyboardButton("Привязать продажу", callback_data=f"ps:s:{identity}")])
        if not closed:
            rows.append([InlineKeyboardButton("Пропустить", callback_data=f"ps:k:{identity}")])
    return InlineKeyboardMarkup(rows) if rows else None


async def send_signal(bot: Bot, chat_id: int, signal: dict) -> DeliveryResult:
    """Deliver an unexpired signal to a chat accepted by verify_chat."""
    try:
        chat_id = parse_chat_id(chat_id)
    except ValueError:
        return DeliveryResult("rejected", reason="chat_id_invalid")
    try:
        text, expiry = _render(signal)
        if signal.get("type") == "technical_setup":
            markup = _setup_buttons(signal, text)
        else:
            markup = reply_markup(signal["id"], "waiting") if signal.get("reply_required") is True else None
    except (AttributeError, OverflowError, OSError, TypeError, ValueError):
        return DeliveryResult("rejected", reason="signal_invalid")
    png = None
    if signal.get("type") == "technical_setup" and signal.get("chart_bars"):
        png = render_signal_chart(signal["symbol"], signal["chart_bars"], signal["plan"])
    if expiry <= time.time():
        return DeliveryResult("rejected", reason="signal_expired")
    try:
        if png:
            caption = _photo_caption(text)
            message = await bot.send_photo(
                chat_id=chat_id, photo=InputFile(png, filename="signal.png"), caption=caption,
                parse_mode=None, reply_markup=_setup_buttons(signal, caption),
                allow_paid_broadcast=False, **TIMEOUTS,
            )
        else:
            message = await bot.send_message(
                chat_id=chat_id, text=text, parse_mode=None, link_preview_options=LinkPreviewOptions(is_disabled=True),
                allow_paid_broadcast=False, reply_markup=markup, **TIMEOUTS,
            )
    except (TelegramError, OSError) as error:
        return _delivery_error(error)
    result = _message_result(message, chat_id)
    return replace(result, photo=True) if png and result.status == "sent" else result


async def edit_signal(
    bot: Bot, chat_id: int, message_id: int, signal: dict, reason: str, *, response_state: str | None = "waiting",
) -> DeliveryResult:
    """Amend the original signal after a source change or expiry."""
    try:
        chat_id = parse_chat_id(chat_id)
    except ValueError:
        return DeliveryResult("rejected", reason="chat_id_invalid")
    if not _is_positive_int(message_id):
        return DeliveryResult("rejected", reason="message_id_invalid")
    try:
        text, _ = _render(signal, reason)
        markup: _ReplyMarkup = {}
        if signal.get("type") == "technical_setup":
            markup["reply_markup"] = _setup_buttons(signal, text, closed=True)
        elif signal.get("reply_required") is True:
            markup["reply_markup"] = reply_markup(signal["id"], response_state)
    except (AttributeError, OverflowError, OSError, TypeError, ValueError):
        return DeliveryResult("rejected", reason="signal_invalid")
    try:
        if signal.get("_telegram_photo") is True:
            caption = _photo_caption(text)
            message = await bot.edit_message_caption(
                chat_id=chat_id, message_id=message_id, caption=caption,
                parse_mode=None, reply_markup=_setup_buttons(signal, caption, closed=True), **TIMEOUTS,
            )
        else:
            message = await bot.edit_message_text(
                chat_id=chat_id, message_id=message_id, text=text, parse_mode=None,
                link_preview_options=LinkPreviewOptions(is_disabled=True), **markup, **TIMEOUTS,
            )
    except (TelegramError, OSError) as error:
        if isinstance(error, BadRequest) and str(error).casefold().startswith("message is not modified"):
            # The requested update already matches the original message.
            return DeliveryResult("sent", message_id=message_id)
        return _delivery_error(error)
    return _message_result(message, chat_id, expected_id=message_id)

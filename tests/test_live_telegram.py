import unittest
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from telegram import Bot
from telegram.constants import ChatType
from telegram.error import BadRequest, Forbidden, InvalidToken, RetryAfter, TimedOut

from live_telegram import (
    DeliveryResult,
    edit_signal,
    parse_chat_id,
    parse_reply_callback,
    send_signal,
    verify_chat,
)

CHAT_ID = 1_234_567_890
NOW = datetime(2026, 11, 25, 11, 34, tzinfo=UTC).timestamp()


def chat(chat_id=CHAT_ID, chat_type=ChatType.PRIVATE):
    return SimpleNamespace(id=chat_id, type=chat_type)


def signal():
    return {
        "id": "signal-01",
        "headline": "Решение <ФРС> *сегодня*\nпо ставке\u202e",
        "url": "https://example.org/release?x=1&y=2",
        "venue": "okx",
        "symbol": "BTC/USDT",
        "side": "buy",
        "expires_at": NOW + 4,
        "evidence": {"reaction_pct": 2.345, "btc_reaction_pct": -0.78, "completed_agents": 50},
        "plan": {
            "entry_min": 12500,
            "entry_max": 12650.75,
            "price": 12550.5,
            "stop": 12450.25,
            "tp1": 12650.75,
            "tp2": 12800,
            "qty": 0.0008,
            "loss": 0.11,
            "reward": 0.18,
            "ratio": 1.63636,
            "stressed_loss_usdt": 0.13,
        },
    }


def technical_setup():
    alert = signal()
    alert["type"] = "technical_setup"
    alert["evidence"].pop("completed_agents")
    plan = alert["plan"]
    for field in ("qty", "loss", "reward", "ratio", "stressed_loss_usdt"):
        plan.pop(field)
    plan.update(entry_max=plan["price"], stressed_ratio=1.15, fee_rate=0.001, extra_cost_per_side=0.001,
                quote_observed_at=NOW - 1, valid_until=NOW + 5)
    return alert


class LiveTelegramTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.bot = AsyncMock(spec=Bot)
        self.bot.get_chat.return_value = chat()
        self.bot.send_message.return_value = SimpleNamespace(message_id=35, chat=chat())
        self.bot.edit_message_text.return_value = SimpleNamespace(message_id=35, chat=chat())
        self.clock = patch("live_telegram.time.time", return_value=NOW)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    async def test_session_chart_is_sent_as_one_photo_and_updated_as_caption(self):
        alert = technical_setup()
        alert["chart_bars"] = [{"time": "fixture"}]
        self.bot.send_photo.return_value = SimpleNamespace(message_id=35, chat=chat())
        self.bot.edit_message_caption.return_value = SimpleNamespace(message_id=35, chat=chat())
        with patch("live_telegram.render_signal_chart", return_value=b"fixture chart"):
            sent = await send_signal(self.bot, CHAT_ID, alert)
        self.assertEqual(sent.message_id, 35)
        self.assertTrue(sent.photo)
        self.bot.send_message.assert_not_awaited()
        assert self.bot.send_photo.await_args is not None
        self.assertIn("BTC/USDT", self.bot.send_photo.await_args.kwargs["caption"])
        self.assertIn("https://example.org/release", self.bot.send_photo.await_args.kwargs["caption"])
        alert["_telegram_photo"] = sent.photo
        self.assertEqual((await edit_signal(self.bot, CHAT_ID, 35, alert, "alert_expired")).status, "sent")
        self.bot.edit_message_caption.assert_awaited_once()
        self.bot.edit_message_text.assert_not_awaited()

    async def test_v3_session_card_makes_manual_execution_and_size_check_explicit(self):
        alert = technical_setup()
        alert["session_id"] = 2
        alert["id"] = "b"*32
        self.assertEqual((await send_signal(self.bot, CHAT_ID, alert)).status, "sent")
        text = self.bot.send_message.await_args.kwargs["text"]
        self.assertIn("Проверить вход сейчас", text)
        self.assertIn("вручную", text)
        self.assertIn("Стоп", text)
        self.assertNotIn("Объём:", text)

    async def test_long_photo_preserves_expiry_and_omits_binding_without_read(self):
        alert = technical_setup()
        alert.update(
            session_id=3, id="c" * 32, chart_bars=[{"time": "fixture"}], headline="📢" * 275,
            url="https://example.org/" + "a" * 950, _read_configured=False,
        )
        self.bot.send_photo.return_value = SimpleNamespace(message_id=35, chat=chat())
        with patch("live_telegram.render_signal_chart", return_value=b"fixture chart"):
            sent = await send_signal(self.bot, CHAT_ID, alert)
        self.assertEqual(sent.status, "sent")
        kwargs = self.bot.send_photo.await_args.kwargs
        caption = kwargs["caption"]
        self.assertIn("Действует до 25.11.2026 14:34:04 МСК", caption)
        self.assertIn("Объём по счёту недоступен", caption)
        self.assertLessEqual(len(caption.encode("utf-16-le")), 2048)
        labels = [button.text for row in kwargs["reply_markup"].inline_keyboard for button in row]
        self.assertIn("Источник новости", labels)
        self.assertIn("Проверить вход сейчас", labels)
        self.assertNotIn("Привязать покупку", labels)

    async def test_expired_session_card_keeps_fill_binding_but_hides_entry(self):
        alert = technical_setup()
        alert.update(session_id=3, id="d" * 32, _read_configured=True)
        result = await edit_signal(self.bot, CHAT_ID, 35, alert, "alert_expired")
        self.assertEqual(result.status, "sent")
        markup = self.bot.edit_message_text.await_args.kwargs["reply_markup"]
        labels = [button.text for row in markup.inline_keyboard for button in row]
        self.assertEqual(labels, ["Привязать покупку", "Привязать продажу"])

    async def test_public_only_venue_card_keeps_price_check_and_omits_order_binding(self):
        alert = technical_setup()
        alert["venue"] = "bybit"
        alert["session_id"] = 1
        alert["id"] = "a" * 32
        result = await send_signal(self.bot, CHAT_ID, alert)
        self.assertEqual(result.status, "sent")
        args = self.bot.send_message.await_args
        assert args is not None
        markup = args.kwargs["reply_markup"]
        actions = {button.callback_data.split(":")[1] for row in markup.inline_keyboard
                   for button in row if button.callback_data}
        self.assertEqual(actions, {"r", "k"})

    def test_parses_only_positive_private_ids(self):
        self.assertEqual(parse_chat_id(CHAT_ID), CHAT_ID)
        self.assertEqual(parse_chat_id(f"  {CHAT_ID} "), CHAT_ID)
        for invalid in ("", "0", "-1", "1e2", "1.5", "+123", "@name", "１２３", "9" * 100, 2 ** 52, True, 1.0, None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Telegram"):
                parse_chat_id(invalid)

    async def test_verifies_exact_private_chat_with_timeouts(self):
        self.assertEqual(await verify_chat(self.bot, CHAT_ID), "ready")
        kwargs = self.bot.get_chat.await_args.kwargs
        self.assertEqual(kwargs["chat_id"], CHAT_ID)
        self.assertGreater(kwargs["connect_timeout"], 0)
        self.assertGreater(kwargs["read_timeout"], 0)
        self.bot.get_chat.return_value = chat(CHAT_ID + 1)
        self.assertEqual(await verify_chat(self.bot, CHAT_ID), "chat_mismatch")
        self.bot.get_chat.return_value = chat(chat_type=ChatType.SUPERGROUP)
        self.assertEqual(await verify_chat(self.bot, CHAT_ID), "chat_not_private")
        self.bot.get_chat.reset_mock()
        self.assertEqual(await verify_chat(self.bot, -CHAT_ID), "chat_id_invalid")
        self.bot.get_chat.assert_not_awaited()

    async def test_verification_sanitizes_error(self):
        self.bot.get_chat.side_effect = InvalidToken("123:secret")
        self.assertEqual(await verify_chat(self.bot, CHAT_ID), "token_invalid")
        self.bot.get_chat.side_effect = Forbidden("blocked 123:secret")
        self.assertEqual(await verify_chat(self.bot, CHAT_ID), "telegram_rejected")
        self.bot.get_chat.side_effect = TimedOut("token=123:secret")
        self.assertEqual(await verify_chat(self.bot, CHAT_ID), "telegram_unavailable")
        self.bot.get_chat.side_effect = RetryAfter(18)
        self.assertEqual(await verify_chat(self.bot, CHAT_ID), "rate_limited")

    async def test_send_formats_plain_text_plan_and_expires_in_moscow_time(self):
        result = await send_signal(self.bot, CHAT_ID, signal())
        self.assertEqual(result, DeliveryResult(status="sent", message_id=35))
        kwargs = self.bot.send_message.await_args.kwargs
        self.assertEqual(kwargs["chat_id"], CHAT_ID)
        self.assertIsNone(kwargs["parse_mode"])
        self.assertFalse(kwargs["allow_paid_broadcast"])
        self.assertTrue(kwargs["link_preview_options"].is_disabled)
        self.assertGreater(kwargs["connect_timeout"], 0)
        self.assertGreater(kwargs["read_timeout"], 0)

        text = kwargs["text"]
        for expected in (
            "Пятница 2", "BTC/USDT", "OKX", "12550.5", "12450.25", "12650.75", "12800",
            "0.0008", "0.13", "25.11.2026 14:34:04 МСК", "Решение <ФРС> *сегодня* по ставке",
            "12500–12650.75", "+2.35%", "-0.78%", "50 агентов",
            "https://example.org/release?x=1&y=2", "signal-01", "цена изменилась",
        ):
            self.assertIn(expected, text)
        self.assertNotIn("\u202e", text)

    async def test_signal_displays_stressed_reward_and_ratio_when_available(self):
        alert = signal()
        alert["plan"]["stressed_reward_usdt"] = 0.15
        alert["plan"]["stressed_ratio"] = 1.15
        self.assertEqual((await send_signal(self.bot, CHAT_ID, alert)).status, "sent")
        text = self.bot.send_message.await_args.kwargs["text"]
        self.assertIn("При обеих целях с повышенными издержками · 0.15 USDT · 1.15 R", text)

    async def test_technical_setup_shows_native_levels_and_no_trade_controls(self):
        alert = technical_setup()
        alert["symbol"] = "ETH/BTC"
        alert["plan"]["quote_asset"] = "BTC"
        alert["reply_required"] = True
        self.assertEqual((await send_signal(self.bot, CHAT_ID, alert)).status, "sent")
        sent = self.bot.send_message.await_args.kwargs
        self.assertIsNone(sent["reply_markup"])
        for expected in ("Технический сигнал", "12500–12550.5 BTC", "12450.25 BTC",
                         "12650.75 BTC", "12800 BTC", "1.15 R", "0.10%", "https://example.org/release"):
            self.assertIn(expected, sent["text"])
        self.assertNotIn("Вошёл", sent["text"])
        self.assertNotIn("Объём:", sent["text"])
        edited = await edit_signal(self.bot, CHAT_ID, 35, alert, "alert_expired", response_state="waiting")
        self.assertEqual(edited.status, "sent")
        kwargs = self.bot.edit_message_text.await_args.kwargs
        self.assertIsNone(kwargs["reply_markup"])
        self.assertIn("Технический сигнал", kwargs["text"])
        self.assertIn("ИСТЁК", kwargs["text"])

    async def test_opt_in_technical_range_displays_headroom(self):
        card = technical_setup()
        card["plan"].update(entry_headroom=True, entry_max=12551)
        self.assertEqual((await send_signal(self.bot, CHAT_ID, card)).status, "sent")
        self.assertIn("12500–12551 USDT", self.bot.send_message.await_args.kwargs["text"])

    async def test_technical_setup_rejects_above_snapshot_entry_or_invalid_fee(self):
        bad_entry = technical_setup()
        bad_entry["plan"]["entry_max"] += 1
        bad_fee = technical_setup()
        bad_fee["plan"]["fee_rate"] = True
        self.assertEqual((await send_signal(self.bot, CHAT_ID, bad_entry)).reason, "signal_invalid")
        self.assertEqual((await send_signal(self.bot, CHAT_ID, bad_fee)).reason, "signal_invalid")
        self.bot.send_message.assert_not_awaited()

    async def test_stale_signal_and_bad_fields_never_touch_transport(self):
        stale = signal()
        stale["expires_at"] = NOW
        self.assertEqual((await send_signal(self.bot, CHAT_ID, stale)).reason, "signal_expired")
        bad_plan = signal()
        bad_plan["plan"]["stop"] = float("nan")
        self.assertEqual((await send_signal(self.bot, CHAT_ID, bad_plan)).reason, "signal_invalid")
        for url in ("http://example.org", "https://u@example.org", "https://bad host.org", "https://example.org/\nfoo"):
            bad_url = {**signal(), "url": url}
            self.assertEqual((await send_signal(self.bot, CHAT_ID, bad_url)).reason, "signal_invalid")
        self.assertEqual((await send_signal(self.bot, -CHAT_ID, signal())).reason, "chat_id_invalid")
        self.bot.send_message.assert_not_awaited()

    async def test_send_maps_unknown_delivery_without_exposing_errors(self):
        self.bot.send_message.side_effect = TimedOut("request https://api.telegram.org/bot123:secret")
        self.assertEqual(await send_signal(self.bot, CHAT_ID, signal()),
                         DeliveryResult(status="unconfirmed", reason="telegram_unavailable"))
        self.bot.send_message.side_effect = BadRequest("token 123:secret")
        self.assertEqual(await send_signal(self.bot, CHAT_ID, signal()),
                         DeliveryResult(status="rejected", reason="telegram_rejected"))
        self.bot.send_message.side_effect = RetryAfter(timedelta(seconds=17))
        self.assertEqual(await send_signal(self.bot, CHAT_ID, signal()),
                         DeliveryResult(status="rate_limited", retry_after=17, reason="rate_limited"))

    async def test_keeps_tiny_price_precision_and_shortens_large_cash_values(self):
        alert = signal()
        alert["symbol"] = "PEPE/USDT"
        alert["plan"].update(
            entry_min=0.00000037, entry_max=0.00000039, price=0.000000381223,
            stop=0.000000368, tp1=0.0000004, tp2=0.00000045,
            loss=0.03123456789, reward=0.2123456789,
        )
        self.assertEqual((await send_signal(self.bot, CHAT_ID, alert)).status, "sent")
        text = self.bot.send_message.await_args.kwargs["text"]
        self.assertIn("0.000000381223", text)
        self.assertIn("0.0312346 USDT", text)
        self.assertIn("0.212346 USDT", text)

    async def test_invalid_reply_is_an_unconfirmed_send(self):
        self.bot.send_message.return_value = SimpleNamespace(message_id=35, chat=chat(CHAT_ID + 1))
        self.assertEqual((await send_signal(self.bot, CHAT_ID, signal())).status, "unconfirmed")
        self.bot.send_message.return_value = SimpleNamespace(message_id=35, chat=chat(chat_type=ChatType.GROUP))
        self.assertEqual((await send_signal(self.bot, CHAT_ID, signal())).status, "unconfirmed")
        self.bot.send_message.return_value = SimpleNamespace(message_id=True, chat=chat())
        self.assertEqual((await send_signal(self.bot, CHAT_ID, signal())).status, "unconfirmed")

    async def test_edit_appends_safe_cancellation_or_expiry_on_original_message(self):
        original = deepcopy(signal())
        for reason, line in (("source_revision_changed", "ОТМЕНЁН"), ("alert_expired", "ИСТЁК")):
            received = await edit_signal(self.bot, CHAT_ID, 35, original, reason)
            self.assertEqual(received, DeliveryResult(status="sent", message_id=35))
            kwargs = self.bot.edit_message_text.await_args.kwargs
            self.assertEqual(kwargs["message_id"], 35)
            self.assertEqual(kwargs["chat_id"], CHAT_ID)
            self.assertTrue(kwargs["link_preview_options"].is_disabled)
            header, status, *_ = kwargs["text"].splitlines()
            self.assertIn(line, status)
            self.assertNotIn("Покупка", header)
            self.assertIn("историческая котировка", kwargs["text"].lower())
            self.assertNotIn("reply_markup", kwargs)
        self.assertEqual(original, signal())
        unknown = "raw secret error 123:secret"
        await edit_signal(self.bot, CHAT_ID, 35, original, unknown)
        self.assertNotIn(unknown, self.bot.edit_message_text.await_args.kwargs["text"])

    async def test_repeated_identical_edit_is_success_and_mismatched_edit_is_unconfirmed(self):
        self.bot.edit_message_text.side_effect = BadRequest("Message is not modified: same content")
        self.assertEqual(await edit_signal(self.bot, CHAT_ID, 35, signal(), "alert_expired"),
                         DeliveryResult(status="sent", message_id=35))
        self.bot.edit_message_text.side_effect = None
        self.bot.edit_message_text.return_value = SimpleNamespace(message_id=36, chat=chat())
        self.assertEqual((await edit_signal(self.bot, CHAT_ID, 35, signal(), "alert_expired")).status,
                         "unconfirmed")
        self.bot.edit_message_text.reset_mock()
        self.assertEqual((await edit_signal(self.bot, CHAT_ID, 0, signal(), "alert_expired")).reason,
                         "message_id_invalid")
        self.bot.edit_message_text.assert_not_awaited()

    async def test_reply_buttons_follow_persisted_state_through_expiry(self):
        alert = {**signal(), "reply_required": True}
        self.assertEqual((await send_signal(self.bot, CHAT_ID, alert)).status, "sent")
        buttons = self.bot.send_message.await_args.kwargs["reply_markup"].inline_keyboard[0]
        self.assertEqual([button.text for button in buttons], ["Вошёл", "Пропуск"])
        enter_data = buttons[0].callback_data
        self.assertEqual(parse_reply_callback(enter_data), ("signal-01", "enter"))
        self.assertIsNone(parse_reply_callback("lq:b:signal-01"))

        for state, labels in (("waiting", ["Вошёл", "Пропуск"]), ("entered", ["Закрыл"]), ("closed", [])):
            await edit_signal(self.bot, CHAT_ID, 35, alert, "alert_expired", response_state=state)
            kwargs = self.bot.edit_message_text.await_args.kwargs
            self.assertIn("ИСТЁК", kwargs["text"])
            markup = kwargs["reply_markup"]
            actual = [button.text for row in markup.inline_keyboard for button in row] if markup else []
            self.assertEqual(actual, labels)

    async def test_non_usdt_price_uses_native_quote_when_plan_matches_pair(self):
        alert = {**signal(), "symbol": "ETH/BTC"}
        self.assertEqual((await send_signal(self.bot, CHAT_ID, alert)).reason, "signal_invalid")
        alert["plan"]["quote_asset"] = "BTC"
        self.assertEqual((await send_signal(self.bot, CHAT_ID, alert)).status, "sent")
        text = self.bot.send_message.await_args.kwargs["text"]
        self.assertIn("12550.5 BTC", text)
        self.assertIn("Объём: 0.0008 ETH", text)
        self.assertIn("Риск по плану: 0.11 USDT", text)

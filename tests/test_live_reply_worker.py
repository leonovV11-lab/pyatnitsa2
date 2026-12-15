import asyncio
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from telegram import Bot, Update
from telegram.constants import ChatType
from telegram.error import Conflict, RetryAfter, TimedOut

from live_account_risk import moscow_day_start
from live_reply_worker import check_reply_transport, run_replies, run_trade_notices
from live_session import SessionJournal
from live_session_assistant import SessionAssistant
from live_trade_notices import TradeNotices
from news_live import LiveJournal

CHAT_ID = 1234567
MESSAGE_ID = 35
ROUTE = "telegram-route"


def chat(owner=CHAT_ID, chat_type=ChatType.PRIVATE):
    return SimpleNamespace(id=owner, type=chat_type)


def callback(update_id, code, *, user=CHAT_ID, target=None, message_id=MESSAGE_ID):
    message = SimpleNamespace(chat=target or chat(), message_id=message_id)
    query = SimpleNamespace(id=f"q{update_id}", data=f"lq:{code}:signal-01", from_user=chat(user), message=message)
    return SimpleNamespace(update_id=update_id, callback_query=query, message=None)


def goal_callback(update_id, action, session_id, day, **kwargs):
    update = callback(update_id, "", **kwargs)
    update.callback_query.data = f"goal:{action}:{session_id}:{int(day)}"
    return update


def command(update_id, text="/skip_pending", *, user=CHAT_ID, target=None):
    message = SimpleNamespace(text=text, chat=target or chat(), from_user=chat(user))
    return SimpleNamespace(update_id=update_id, callback_query=None, message=message)


class LiveReplyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.bot = AsyncMock(spec=Bot)
        self.slots = Mock()
        self.wake = asyncio.Event()

    async def run_until_conflict(self, *updates):
        self.bot.get_updates.side_effect = [updates, Conflict("sensitive transport detail")]
        with patch("live_reply_worker.emit") as log, self.assertRaisesRegex(RuntimeError, "^telegram_polling_conflict$"):
            await run_replies(self.bot, CHAT_ID, ROUTE, self.slots, self.wake)
        self.assertNotIn("sensitive transport detail", str(log.call_args_list))
        self.bot.delete_webhook.assert_not_awaited()

    async def test_only_private_owner_may_use_buttons_on_matching_message(self):
        self.slots.respond.side_effect = ["invalid", "entered", "closed"]
        self.slots.state.side_effect = ["entered", "closed"]
        await self.run_until_conflict(
            callback(1, "e", user=CHAT_ID + 1),
            callback(2, "e", target=chat(chat_type=ChatType.GROUP)),
            callback(3, "e", target=chat(CHAT_ID + 1)),
            callback(4, "x"),
            callback(5, "e", message_id=MESSAGE_ID + 1),
            callback(6, "e"),
            callback(7, "c"),
        )
        self.assertEqual(self.slots.respond.call_args_list, [
            call("signal-01", "enter", route=ROUTE, message_id=MESSAGE_ID + 1),
            call("signal-01", "enter", route=ROUTE, message_id=MESSAGE_ID),
            call("signal-01", "close", route=ROUTE, message_id=MESSAGE_ID),
        ])
        self.assertEqual(self.bot.answer_callback_query.await_count, 3)
        first, second = self.bot.edit_message_reply_markup.await_args_list
        self.assertEqual(first.kwargs["reply_markup"].inline_keyboard[0][0].text, "Закрыл")
        self.assertIsNone(second.kwargs["reply_markup"])
        self.assertTrue(self.wake.is_set())
        self.assertEqual(self.bot.get_updates.await_args.kwargs["offset"], 8)
        self.assertEqual(self.bot.get_updates.await_args.kwargs["allowed_updates"],
                         (Update.CALLBACK_QUERY, Update.MESSAGE))

    async def test_skip_removes_buttons_and_wakes_scheduler(self):
        self.slots.respond.return_value = "skipped"
        self.slots.state.return_value = "skipped"
        await self.run_until_conflict(callback(1, "s"))
        self.slots.respond.assert_called_once_with("signal-01", "skip", route=ROUTE, message_id=MESSAGE_ID)
        self.assertIsNone(self.bot.edit_message_reply_markup.await_args.kwargs["reply_markup"])
        self.assertTrue(self.wake.is_set())

    async def test_keyboard_timeout_retries_without_repeating_ledger_change(self):
        self.slots.respond.return_value = "entered"
        self.slots.state.return_value = "entered"
        self.bot.edit_message_reply_markup.side_effect = [TimedOut("secret"), True]
        with patch("live_reply_worker.asyncio.sleep", new_callable=AsyncMock) as sleep:
            await self.run_until_conflict(callback(1, "e"))
        self.slots.respond.assert_called_once()
        self.assertEqual(self.bot.edit_message_reply_markup.await_count, 2)
        sleep.assert_awaited_once_with(0.25)
        self.assertTrue(self.wake.is_set())

    async def test_skip_pending_command_is_private_and_owner_only(self):
        self.slots.skip_pending.return_value = "skipped"
        await self.run_until_conflict(command(1, user=CHAT_ID + 1), command(2), command(3, target=chat(123)))
        self.slots.skip_pending.assert_called_once_with(ROUTE)
        self.assertTrue(self.wake.is_set())
        self.assertEqual(self.bot.send_message.await_args.kwargs["chat_id"], CHAT_ID)

    async def test_preflight_checks_existing_webhook_without_deleting_it(self):
        self.bot.get_webhook_info.return_value = SimpleNamespace(url="")
        self.assertEqual(await check_reply_transport(self.bot), "ready")
        self.bot.get_webhook_info.return_value = SimpleNamespace(url="https://example.com/private-token")
        self.assertEqual(await check_reply_transport(self.bot), "webhook_configured")
        self.bot.get_webhook_info.side_effect = TimedOut("secret")
        self.assertEqual(await check_reply_transport(self.bot), "telegram_unavailable")
        self.bot.delete_webhook.assert_not_awaited()
        self.bot.get_updates.assert_not_awaited()

    async def test_expired_session_report_records_telegram_ack_after_restart(self):
        with TemporaryDirectory() as folder:
            live = LiveJournal(Path(folder) / "live.sqlite3")
            journal = SessionJournal(live.connect)
            journal.handle(ROUTE, 1, "/start", as_of=1)
            journal.handle(ROUTE, 2, "OKX, 100 USDT, 1м", as_of=2)
            journal.handle(ROUTE, 3, "Нет активов", as_of=3)
            journal.handle(ROUTE, 4, "Начать", as_of=4)
            assistant = SessionAssistant(journal, ROUTE, None, live.telegram.count_session_sent)
            self.bot.send_message.return_value = SimpleNamespace(chat=chat(), message_id=42)
            with (
                patch("live_reply_worker.asyncio.sleep", new=AsyncMock(side_effect=asyncio.CancelledError)),
                patch("live_reply_worker.emit"),
                self.assertRaises(asyncio.CancelledError),
            ):
                await run_trade_notices(self.bot, CHAT_ID, assistant, TradeNotices(live.connect))
            self.assertIn("Сессия завершена", self.bot.send_message.await_args.kwargs["text"])
            with closing(live.connect()) as db:
                self.assertEqual(db.execute("SELECT phase FROM live_sessions").fetchone()[0], "ended")
            self.assertEqual(TradeNotices(live.connect).health(ROUTE), {"sent": 1})

    async def test_daily_goal_buttons_require_private_owner_current_day_and_session(self):
        now = 1_800_000_000
        day = moscow_day_start(now)
        with TemporaryDirectory() as folder:
            live = LiveJournal(Path(folder) / "live.sqlite3")
            journal = SessionJournal(live.connect)
            journal.handle(ROUTE, 1, "/start", as_of=now - 4)
            journal.handle(ROUTE, 2, "OKX, 100 USDT, 1ч", as_of=now - 3)
            journal.handle(ROUTE, 3, "Нет активов", as_of=now - 2)
            journal.handle(ROUTE, 4, "Начать", as_of=now - 1)
            session = journal.active(ROUTE, as_of=now)
            assistant = SessionAssistant(journal, ROUTE, None, live.telegram.count_session_sent)
            positions = AsyncMock()
            self.bot.get_webhook_info.return_value = SimpleNamespace(url="")

            def updates(*, offset, **_):
                if offset is None:
                    return [
                        goal_callback(5, "stop", session.id, day, user=CHAT_ID + 1),
                        goal_callback(6, "stop", session.id, day, target=chat(chat_type=ChatType.GROUP)),
                        goal_callback(7, "stop", session.id, day - 86400),
                        goal_callback(8, "stop", session.id + 1, day),
                        goal_callback(9, "continue", session.id, day),
                    ]
                if offset == 10:
                    self.assertEqual(journal.active(ROUTE, as_of=now), session)
                    self.assertFalse(self.wake.is_set())
                    return [goal_callback(10, "stop", session.id, day), goal_callback(11, "stop", session.id, day)]
                raise asyncio.CancelledError

            self.bot.get_updates.side_effect = updates
            with (
                patch("live_reply_worker.time.time", return_value=now),
                patch("live_reply_worker.emit"),
                self.assertRaises(asyncio.CancelledError),
            ):
                await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake, assistant=assistant, positions=positions)

            answers = [item.kwargs for item in self.bot.answer_callback_query.await_args_list]
            self.assertEqual([item["callback_query_id"] for item in answers], ["q7", "q8", "q9", "q10", "q11"])
            self.assertIn("недоступен", answers[0]["text"])
            self.assertIn("другой сессии", answers[1]["text"])
            self.assertIn("Продолжаю", answers[2]["text"])
            self.assertIn("другой сессии", answers[4]["text"])
            self.assertIsNone(journal.active(ROUTE, as_of=now))
            self.assertTrue(self.wake.is_set())
            self.bot.send_message.assert_awaited_once()
            self.assertIn("Сессия завершена", self.bot.send_message.await_args.kwargs["text"])
            positions.callback.assert_not_awaited()

    async def test_technical_mode_answers_private_commands_without_processing_trade_replies(self):
        self.bot.get_webhook_info.return_value = SimpleNamespace(url="")
        self.bot.get_updates.side_effect = [
            Conflict("sensitive transport detail"),
            [
                command(1, "/start", user=CHAT_ID + 1),
                command(2, "/start", target=chat(chat_type=ChatType.GROUP)),
                command(3, "/start details"),
                command(4, "/status"),
                command(5, "/help"),
                command(6, "/skip_pending"),
                callback(7, "e"),
                command(8, "/unknown"),
            ],
            asyncio.CancelledError,
        ]
        with (
            patch("live_reply_worker.emit") as log,
            patch("live_reply_worker.asyncio.sleep", new_callable=AsyncMock) as sleep,
            self.assertRaises(asyncio.CancelledError),
        ):
            await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake)
        sleep.assert_awaited_once_with(1)
        sends = [item.kwargs for item in self.bot.send_message.await_args_list]
        self.assertEqual(len(sends), 3)
        self.assertIn("Пятница 2", sends[0]["text"])
        self.assertIn("технических сигналов", sends[1]["text"])
        self.assertIn("/status", sends[2]["text"])
        self.assertTrue(all(item["chat_id"] == CHAT_ID and not item["allow_paid_broadcast"] for item in sends))
        self.assertEqual(self.bot.get_updates.await_args_list[-1].kwargs["offset"], 9)
        self.assertEqual(self.bot.get_updates.await_args_list[-1].kwargs["allowed_updates"], (Update.MESSAGE,))
        self.assertFalse(self.wake.is_set())
        self.bot.answer_callback_query.assert_not_awaited()
        self.bot.delete_webhook.assert_not_awaited()
        self.assertNotIn("sensitive transport detail", str(log.call_args_list))

    async def test_paper_arena_is_owner_only_and_bypasses_positions(self):
        self.bot.get_webhook_info.return_value = SimpleNamespace(url="")
        self.bot.get_updates.side_effect = [
            [command(1, "/arena_paper BTC", user=CHAT_ID+1),
             command(2, "/arena_paper BTC", target=chat(chat_type=ChatType.GROUP)),
             command(3, "/arena_paper BTC")],
            asyncio.CancelledError,
        ]
        positions = SimpleNamespace(command=AsyncMock(), callback=AsyncMock())
        assistant = SimpleNamespace(handle=AsyncMock())
        with (patch("live_reply_worker.arena_owner_reply", new_callable=AsyncMock,
                    return_value="Историческое демо") as replay,
              patch("live_reply_worker.emit"),
              self.assertRaises(asyncio.CancelledError)):
            await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake,
                              assistant=assistant, positions=positions)
        replay.assert_awaited_once_with("/arena_paper BTC")
        positions.command.assert_not_awaited()
        assistant.handle.assert_not_awaited()
        self.bot.send_message.assert_awaited_once()
        self.assertIn("Историческое демо",self.bot.send_message.await_args.kwargs["text"])

    async def test_technical_commands_leave_an_existing_webhook_alone(self):
        self.bot.get_webhook_info.return_value = SimpleNamespace(url="https://example.com/hook")
        self.bot.get_updates.side_effect = Conflict("existing webhook")
        with patch("live_reply_worker.emit"):
            await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake)
        self.bot.get_updates.assert_not_awaited()
        self.bot.delete_webhook.assert_not_awaited()

    async def test_polling_retries_failures_without_leaking_details(self):
        self.bot.get_updates.side_effect = [TimedOut("secret"), RetryAfter(8), Conflict("secret")]
        with (
            patch("live_reply_worker.asyncio.sleep", new_callable=AsyncMock) as sleep,
            patch("live_reply_worker.emit") as log,
            self.assertRaisesRegex(RuntimeError, "^telegram_polling_conflict$"),
        ):
            await run_replies(self.bot, CHAT_ID, ROUTE, self.slots, self.wake)
        self.assertEqual(sleep.await_args_list, [call(1), call(8)])
        self.assertNotIn("secret", str(log.call_args_list))
        self.assertFalse(self.wake.is_set())

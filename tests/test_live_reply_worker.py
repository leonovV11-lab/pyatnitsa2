import asyncio
import unittest
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from telegram import Bot, Update
from telegram.constants import ChatType
from telegram.error import Conflict, RetryAfter, TimedOut

from live_reply_worker import check_reply_transport, run_replies, run_trade_notices
from live_session import SessionJournal, moscow_week_start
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


def goal_callback(update_id, action, session_id, week, **kwargs):
    update = callback(update_id, "", **kwargs)
    update.callback_query.data = f"wgoal:{action}:{session_id}:{int(week)}:5:v2"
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

    async def test_radar_toggles_require_a_timestamp_in_the_active_session(self):
        now = 1_800_000_000
        assistant = Mock()
        assistant.journal.active.return_value = SimpleNamespace(started_at=now - 60, ends_at=now + 60)
        positions = AsyncMock()
        positions.command.return_value = SimpleNamespace(text="ok", reply_to=None, choices=())
        updates = []
        for i, (text, offset) in enumerate((
            ("/radar_on", -61), ("/radar_off", -61), ("/radar_on", None),
            ("/radar_on\nextra", -61), ("/radar_on", -10), ("/radar_off", -1),
        )):
            msg = command(i, text)
            if offset is not None:
                msg.message.date = datetime.fromtimestamp(now + offset, UTC)
            updates.append(msg)
        self.bot.get_webhook_info.return_value = SimpleNamespace(url="")
        self.bot.get_updates.side_effect = [updates, asyncio.CancelledError]
        self.bot.send_message.return_value = SimpleNamespace(chat=chat(), message_id=42)
        with (patch("live_reply_worker.time.time", return_value=now), patch("live_reply_worker.emit"),
              self.assertRaises(asyncio.CancelledError)):
            await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake, assistant=assistant, positions=positions)
        self.assertEqual(positions.command.await_args_list, [call("/radar_on"), call("/radar_off")])
        self.assertEqual(self.bot.send_message.await_count, len(updates))
        assistant.handle.assert_not_called()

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

    def weekly_session(self, folder, now):
        live = LiveJournal(Path(folder) / "live.sqlite3")
        journal = SessionJournal(live.connect)
        for i, text in enumerate(("/start", "OKX, 100 USDT, 1ч", "Нет активов", "Начать"), 1):
            journal.handle(ROUTE, i, text, as_of=now - 5 + i)
        session = journal.active(ROUTE, as_of=now)
        assert session is not None
        self.bot.get_webhook_info.return_value = SimpleNamespace(url="")
        return SessionAssistant(journal, ROUTE, None, live.telegram.count_session_sent), session

    async def test_notices_reject_legacy_five_ten_daily_and_expired_even_after_threshold_change(self):
        now = int(moscow_week_start(1_800_000_000))
        with TemporaryDirectory() as folder:
            assistant, session = self.weekly_session(folder, now)
            notices = TradeNotices(assistant.journal.connect)
            notices.enqueue(ROUTE, f"daily-target:okx:{now}:20", {"text": "old day"}, as_of=now)
            notices.enqueue(ROUTE, f"weekly-target:okx:{now - 7 * 86400}:5:v2", {"text": "old week"}, as_of=now - 5)
            notices.enqueue(ROUTE, f"weekly-target:okx:{now}:5", {"text": "old goal"}, as_of=now - 1)
            notices.enqueue(ROUTE, f"weekly-target:okx:{now}:10", {"text": "previous goal"}, as_of=now - 1)
            with closing(assistant.journal.connect()) as db, db:
                db.execute("INSERT INTO live_weekly_targets VALUES(?,?,?,?,?)", (ROUTE, "okx", now, 5, now))
            choice = f"wgoal:continue:{session.id}:{now}:5:v2"
            notices.enqueue(ROUTE, f"weekly-target:okx:{now}:5:v2",
                            {"text": "current week", "choices": [("Да", choice)]}, as_of=now)
            self.bot.send_message.return_value = SimpleNamespace(chat=chat(), message_id=42)
            with (
                patch("live_reply_worker.time.time", return_value=now),
                patch("live_reply_worker.asyncio.sleep", new=AsyncMock(side_effect=asyncio.CancelledError)),
                patch("live_reply_worker.emit"),
                self.assertRaises(asyncio.CancelledError),
            ):
                await run_trade_notices(self.bot, CHAT_ID, assistant, notices)
            self.bot.send_message.assert_awaited_once()
            message = self.bot.send_message.await_args.kwargs
            self.assertEqual(message["text"], "current week")
            self.assertEqual(message["reply_markup"].inline_keyboard[0][0].callback_data, choice)
            self.assertEqual(notices.health(ROUTE), {"rejected": 2, "superseded": 2, "sent": 1})

    async def test_weekly_goal_buttons_require_private_owner_current_week_session_and_verified_target(self):
        now = 1_800_000_000
        week = moscow_week_start(now)
        with TemporaryDirectory() as folder:
            assistant, session = self.weekly_session(folder, now)
            journal = assistant.journal
            positions = AsyncMock()
            with closing(journal.connect()) as db, db:
                db.executemany("INSERT INTO live_weekly_targets VALUES(?,?,?,?,?)", [
                    ("other-route", "okx", week, 5, now),
                    (ROUTE, "binance", week, 5, now),
                    (ROUTE, "okx", week - 7 * 86400, 5, week - 60),
                ])

            def updates(*, offset, **_):
                if offset is None:
                    return [
                        goal_callback(5, "continue", session.id, week),
                        goal_callback(6, "stop", session.id, week),
                    ]
                if offset == 7:
                    self.assertEqual(journal.active(ROUTE, as_of=now), session)
                    with closing(journal.connect()) as db, db:
                        db.execute("INSERT INTO live_weekly_targets VALUES(?,?,?,?,?)", (ROUTE, "okx", week, 5, now))
                    legacy = goal_callback(11, "stop", session.id, week)
                    legacy.callback_query.data = f"goal:stop:{session.id}:{int(week)}"
                    return [
                        goal_callback(7, "stop", session.id, week, user=CHAT_ID + 1),
                        goal_callback(8, "stop", session.id, week, target=chat(chat_type=ChatType.GROUP)),
                        goal_callback(9, "stop", session.id, week - 7 * 86400),
                        goal_callback(10, "stop", session.id + 1, week),
                        legacy,
                        goal_callback(12, "continue", session.id, week),
                    ]
                if offset == 13:
                    self.assertEqual(journal.active(ROUTE, as_of=now), session)
                    self.assertFalse(self.wake.is_set())
                    return [goal_callback(13, "stop", session.id, week), goal_callback(14, "stop", session.id, week)]
                raise asyncio.CancelledError

            self.bot.get_updates.side_effect = updates
            with (
                patch("live_reply_worker.time.time", return_value=now),
                patch("live_reply_worker.emit"),
                self.assertRaises(asyncio.CancelledError),
            ):
                await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake, assistant=assistant, positions=positions)

            answers = {item.kwargs["callback_query_id"]: item.kwargs["text"]
                       for item in self.bot.answer_callback_query.await_args_list}
            self.assertEqual(list(answers), ["q5", "q6", "q9", "q10", "q11", "q12", "q13", "q14"])
            self.assertIn("не подтверждено", answers["q5"])
            self.assertIn("не подтверждено", answers["q6"])
            self.assertIn("недоступен", answers["q9"])
            self.assertIn("другой сессии", answers["q10"])
            self.assertIn("недоступен", answers["q11"])
            self.assertIn("Продолжаю", answers["q12"])
            self.assertIn("другой сессии", answers["q14"])
            self.assertIsNone(journal.active(ROUTE, as_of=now))
            self.assertTrue(self.wake.is_set())
            self.bot.send_message.assert_awaited_once()
            self.assertIn("Сессия завершена", self.bot.send_message.await_args.kwargs["text"])
            positions.callback.assert_not_awaited()

    async def test_previous_five_and_ten_buttons_cannot_stop_the_session_when_the_threshold_returns(self):
        now = 1_800_000_000
        week = int(moscow_week_start(now))
        with TemporaryDirectory() as folder:
            assistant, session = self.weekly_session(folder, now)

            def updates(*, offset, **_):
                if offset is None:
                    return [goal_callback(5, "stop", session.id, week)]
                if offset == 6:
                    self.assertEqual(assistant.journal.active(ROUTE, as_of=now), session)
                    with closing(assistant.journal.connect()) as db, db:
                        db.execute("INSERT INTO live_weekly_targets VALUES(?,?,?,?,?)", (ROUTE, "okx", week, 10, now))
                    old = []
                    for action in ("stop", "continue"):
                        for suffix in ("", ":5", ":10", ":10:v2"):
                            item = callback(6 + len(old), "")
                            item.callback_query.data = f"wgoal:{action}:{session.id}:{week}{suffix}"
                            old.append(item)
                    return old
                raise asyncio.CancelledError

            self.bot.get_updates.side_effect = updates
            with (
                patch("live_reply_worker.time.time", return_value=now),
                patch("live_reply_worker.emit"),
                self.assertRaises(asyncio.CancelledError),
            ):
                await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake, assistant=assistant)
            answers = [item.kwargs["text"] for item in self.bot.answer_callback_query.await_args_list]
            self.assertEqual(len(answers), 9)
            self.assertIn("не подтверждено", answers[0])
            self.assertTrue(all("недоступен" in text for text in answers[1:]))
            self.assertEqual(assistant.journal.active(ROUTE, as_of=now), session)
            self.assertFalse(self.wake.is_set())
            self.bot.send_message.assert_not_awaited()

    async def test_week_change_during_acknowledgment_does_not_stop_session(self):
        monday = moscow_week_start(1_800_000_000)
        now = monday - 1
        week = moscow_week_start(now)
        with TemporaryDirectory() as folder:
            assistant, session = self.weekly_session(folder, now)
            with closing(assistant.journal.connect()) as db, db:
                db.execute("INSERT INTO live_weekly_targets VALUES(?,?,?,?,?)", (ROUTE, "okx", week, 5, now))
            self.bot.get_updates.side_effect = [[goal_callback(5, "stop", session.id, week)], asyncio.CancelledError]
            with (
                patch("live_reply_worker.time") as clock,
                patch("live_reply_worker.emit"),
                self.assertRaises(asyncio.CancelledError),
            ):
                clock.time.side_effect = [now, monday]
                await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake, assistant=assistant)
            self.assertEqual(assistant.journal.active(ROUTE, as_of=monday), session)
            self.assertFalse(self.wake.is_set())
            self.assertIn("Началась новая неделя", self.bot.send_message.await_args.kwargs["text"])

    async def test_v3_receiver_recovers_and_tracks_delay_without_payload(self):
        from telegram.error import Forbidden

        with TemporaryDirectory() as root:
            assistant, _ = self.weekly_session(root, 1_800_000_000)
            self.bot.get_webhook_info.side_effect = [
                SimpleNamespace(url="https://invalid.example/private"), SimpleNamespace(url=""),
                SimpleNamespace(url=""),
            ]
            self.bot.send_message.return_value = SimpleNamespace(chat=chat(), message_id=42)
            msg = command(5, "/status extra_private_text")
            msg.message.date = datetime.fromtimestamp(1_799_999_994, UTC)
            self.bot.get_updates.side_effect = [Forbidden("secret"), [], [msg], asyncio.CancelledError]
            with (
                patch("live_reply_worker.time.time", return_value=1_800_000_000),
                patch("live_reply_worker.asyncio.sleep", new_callable=AsyncMock) as sleep,
                patch("live_reply_worker.emit") as log,
                self.assertRaises(asyncio.CancelledError),
            ):
                await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake, assistant=assistant)
            self.bot.delete_webhook.assert_not_awaited()
            self.assertGreaterEqual(sleep.await_count, 2)
            events = [entry.args[0] for entry in log.call_args_list]
            for secret in ("secret", "extra_private_text", "invalid.example", str(CHAT_ID), ROUTE):
                self.assertNotIn(secret, str(events))
            self.assertTrue(any(e.get("status") == "telegram_polling_rejected" for e in events))
            self.assertTrue(any(e["type"] == "telegram_poll" and e["updates"] == 0 for e in events))
            self.assertTrue(any(e["type"] == "telegram_response" and e["message_age_ms"] == 6000
                                and e["status"] == "sent" for e in events))
            self.assertIn("Опрос Telegram", self.bot.send_message.await_args.kwargs["text"])
            self.assertEqual(self.bot.get_updates.await_args.kwargs["offset"], 6)

    async def test_receiver_keeps_offset_on_recovery_and_does_not_claim_unconfirmed_response(self):
        from telegram.error import BadRequest, InvalidToken

        with TemporaryDirectory() as root:
            assistant, _ = self.weekly_session(root, 1_800_000_000)
            self.bot.get_webhook_info.side_effect = [
                InvalidToken("secret"), SimpleNamespace(url=""), SimpleNamespace(url=""),
            ]
            self.bot.send_message.return_value = SimpleNamespace(chat=chat(CHAT_ID + 1), message_id=42)
            self.bot.get_updates.side_effect = [
                [command(5, "/status")], BadRequest("secret"), [command(6, "/help")], asyncio.CancelledError,
            ]
            with (
                patch("live_reply_worker.time.time", return_value=1_800_000_000),
                patch("live_reply_worker.asyncio.sleep", new_callable=AsyncMock) as sleep,
                patch("live_reply_worker.emit") as log,
                self.assertRaises(asyncio.CancelledError),
            ):
                await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake, assistant=assistant)
            self.assertEqual([u.kwargs["offset"] for u in self.bot.get_updates.await_args_list], [None, 6, 6, 7])
            self.assertEqual(sleep.await_args_list, [call(60), call(60)])
            events = [entry.args[0] for entry in log.call_args_list]
            self.assertNotIn("secret", str(events))
            self.assertNotIn("command_replied", str(events))
            self.assertEqual([e["status"] for e in events if e["type"] == "telegram_response"],
                             ["unconfirmed", "unconfirmed"])

    async def test_help_distinguishes_weekly_goal_from_day_and_session_reports(self):
        with TemporaryDirectory() as folder:
            assistant, _ = self.weekly_session(folder, 1_800_000_000)
            positions = AsyncMock()
            positions.command.return_value = None
            self.bot.get_updates.side_effect = [[command(5, "/help")], asyncio.CancelledError]
            with (
                patch("live_reply_worker.time.time", return_value=1_800_000_000),
                patch("live_reply_worker.emit"),
                self.assertRaises(asyncio.CancelledError),
            ):
                await run_replies(self.bot, CHAT_ID, ROUTE, None, self.wake, assistant=assistant, positions=positions)
            help_text = self.bot.send_message.await_args.kwargs["text"]
            lines = {line.split()[0]: line for line in help_text.splitlines() if line.startswith("/")}
            self.assertIn("недельной цели +5%", lines["/week"])
            self.assertNotIn("цел", lines["/day"])
            self.assertIn("12 часов", lines["/12h"])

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
        positions = Mock(command=AsyncMock(), callback=AsyncMock())
        assistant = Mock(spec=SessionAssistant, handle=AsyncMock())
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

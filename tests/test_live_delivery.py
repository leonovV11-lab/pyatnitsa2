import json
import time
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from live_delivery import TelegramPublisher
from live_telegram import DeliveryResult
from news_live import LiveJournal, run
from official_news import NewsItem


def issue(journal, now, *, route="owner"):
    event = journal.observe(NewsItem(
        id="release", source="fed", publisher="Federal Reserve", title="FOMC statement",
        url="https://www.federalreserve.gov/newsevents/pressreleases/example.htm",
        published_at=now - 3600, fetched_at=now - 1800, revision="revision",
    ))
    return journal.issue(event, "okx", "BTC/USDT", {"loss": 2.0}, cap=10, as_of=now, telegram_route=route)


def queue_setup(journal, now, *, expires_at) -> dict:
    payload = {"type": "technical_setup", "id": "setup-alert"}
    with closing(journal.connect()) as db, db:
        db.execute("""
            INSERT INTO live_setups (id,event_id,revision,source,venue,symbol,issued_at,expires_at,status,payload)
            VALUES (?, 'release', 'revision', 'fed', 'okx', 'BTC/USDT', ?, ?, 'active', ?)
        """, (payload["id"], now, expires_at, json.dumps(payload)))
        journal.telegram.enqueue(db, payload["id"], "owner", now)
    return payload


class DeliveryJournalTests(unittest.TestCase):
    def test_session_assistant_skips_pending_cards_from_before_upgrade(self):
        now = time.time()
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "news.sqlite3")
            queue_setup(journal, now, expires_at=now + 5)
            self.assertIsNone(journal.telegram.claim_send("owner", now, session_only=True))
            self.assertEqual(journal.telegram.counts(), {"skipped": 1})

    def test_v3_session_counts_include_expiry_and_isolate_owner(self):
        now = time.time()
        with TemporaryDirectory() as root:
            live = LiveJournal(Path(root) / "news.sqlite3")
            setup = queue_setup(live, now, expires_at=now+5)
            setup["session_id"] = 81
            with closing(live.connect()) as db, db:
                db.execute("UPDATE live_setups SET payload=?", (json.dumps(setup),))
            self.assertEqual(live.telegram.session_counts("owner", 81)["pending"], 1)
            self.assertIsNone(live.telegram.claim_send("owner", now+5))
            result = live.telegram.session_counts("owner", 81)
            self.assertEqual((result["created"], result["sent"], result["expired"]), (1, 0, 1))
            self.assertEqual(live.telegram.session_counts("other", 81)["created"], 0)
            self.assertEqual(live.telegram.session_counts("owner", 82)["created"], 0)

    def test_queued_cards_from_ended_session_cannot_delay_current_cards(self):
        from live_session import SessionJournal

        now = time.time()
        with TemporaryDirectory() as root:
            live = LiveJournal(Path(root) / "news.sqlite3")
            sessions = SessionJournal(live.connect)
            for i, step in enumerate(("/start", "OKX, 100 USDT, 1ч", "Нет активов", "Начать"), 1):
                sessions.handle("owner", i, step, as_of=now)
            with closing(live.connect()) as db, db:
                for i, session_id in enumerate((99, 99, 1)):
                    signal_id = f"card-{i}"
                    payload = {"session_id": session_id, "id": signal_id}
                    db.execute("""
                        INSERT INTO live_setups (id,event_id,revision,source,venue,symbol,issued_at,expires_at,status,payload)
                        VALUES (?, ?, 'rev', 'fed', 'okx', 'BTC/USDT', ?, ?, 'active', ?)
                    """, (signal_id, signal_id, now + i, now + 5, json.dumps(payload)))
                    live.telegram.enqueue(db, signal_id, "owner", now)
            current = live.telegram.claim_send("owner", now + 2, session_only=True)
            self.assertEqual(current, {"session_id": 1, "id": "card-2"})
            self.assertEqual(live.telegram.session_counts("owner", 99)["skipped"], 2)
            self.assertEqual(live.telegram.session_counts("owner", 1)["pending"], 1)
            self.assertIsNone(live.telegram.claim_send("owner", now + 32, session_only=True))
            self.assertEqual(live.telegram.session_counts("owner", 1)["unconfirmed"], 1)

    def test_photo_delivery_keeps_edit_format_across_restart(self):
        now = time.time()
        with TemporaryDirectory() as root:
            path = Path(root) / "news.sqlite3"
            journal = LiveJournal(path)
            signal = queue_setup(journal, now, expires_at=now + 5)
            journal.telegram.claim_send("owner", now)
            journal.telegram.finish_send(signal["id"], DeliveryResult("sent", message_id=21, photo=True), now)
            result = LiveJournal(path).telegram.claim_update("owner", now + 5)
            self.assertEqual(result, ({**signal, "_telegram_photo": True}, 21, "alert_expired"))

    def test_technical_setup_uses_same_durable_outbox_without_reserving_trade(self):
        now = time.time()
        with TemporaryDirectory() as root:
            path = Path(root) / "news.sqlite3"
            writer = LiveJournal(path)
            setup = queue_setup(writer, now, expires_at=now + 5)
            reopened = LiveJournal(path)
            self.assertIsNone(reopened.telegram.claim_send("different-owner", now))
            self.assertEqual(writer.telegram.claim_send("owner", now), setup)
            self.assertIsNone(reopened.telegram.claim_send("owner", now))
            writer.telegram.finish_send(setup["id"], DeliveryResult("sent", message_id=21), now + 1)

            trade = issue(reopened, now + 1)
            self.assertIsNotNone(trade)
            self.assertEqual(reopened.telegram.claim_send("owner", now + 1), trade)
            self.assertEqual(reopened.telegram.claim_update("owner", now + 5), (setup, 21, "alert_expired"))
            self.assertIsNone(writer.telegram.claim_update("owner", now + 5))

    def test_expired_technical_setup_is_skipped_before_first_delivery(self):
        now = time.time()
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "news.sqlite3")
            queue_setup(journal, now, expires_at=now + 5)
            self.assertIsNone(journal.telegram.claim_send("owner", now + 5))
            self.assertEqual(journal.telegram.counts(), {"skipped": 1})

    def test_only_one_process_can_claim_an_alert_for_its_recipient(self):
        now = time.time()
        with TemporaryDirectory() as root:
            path = Path(root) / "news.sqlite3"
            first = LiveJournal(path)
            alert = issue(first, now)
            second = LiveJournal(path)
            self.assertIsNone(second.telegram.claim_send("different-owner", now))
            self.assertIsNotNone(first.telegram.claim_send("owner", now))
            self.assertIsNone(second.telegram.claim_send("owner", now))
            assert alert is not None
            first.telegram.finish_send(alert["id"], DeliveryResult("sent", message_id=21), now + 1)
            self.assertEqual(second.telegram.counts()["sent"], 1)
            self.assertIsNone(second.telegram.claim_send("owner", now + 2))

    def test_lost_confirmation_is_never_resent_after_restart(self):
        now = time.time()
        with TemporaryDirectory() as root:
            path = Path(root) / "news.sqlite3"
            first = LiveJournal(path)
            issue(first, now)
            self.assertIsNotNone(first.telegram.claim_send("owner", now))
            second = LiveJournal(path)
            self.assertIsNone(second.telegram.claim_send("owner", now + 30))
            self.assertEqual(second.telegram.counts()["unconfirmed"], 1)

    def test_expired_signal_is_skipped(self):
        now = time.time()
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "news.sqlite3")
            issue(journal, now)
            self.assertIsNone(journal.telegram.claim_send("owner", now + 6))
            self.assertEqual(journal.telegram.counts()["skipped"], 1)

    def test_only_explicitly_rate_limited_response_can_retry_before_expiration(self):
        now = time.time()
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "news.sqlite3")
            alert = issue(journal, now)
            self.assertIsNotNone(journal.telegram.claim_send("owner", now))
            assert alert is not None
            journal.telegram.finish_send(alert["id"], DeliveryResult("rate_limited", retry_after=1), now + 1)
            self.assertIsNone(journal.telegram.claim_send("owner", now + 1.5))
            self.assertIsNotNone(journal.telegram.claim_send("owner", now + 2.5))
            journal.telegram.finish_send(alert["id"], DeliveryResult("rate_limited", retry_after=1), now + 2.5)
            self.assertIsNone(journal.telegram.claim_send("owner", now + 3.5))


class TelegramPublisherTests(unittest.IsolatedAsyncioTestCase):
    async def test_telegram_check_verifies_private_chat_without_running_monitor_or_sending(self):
        options = SimpleNamespace(telegram=False, telegram_check=True, telegram_chat_id=1234)
        bot = AsyncMock()
        bot.__aenter__.return_value = bot
        with (
            patch("news_live.Bot", return_value=bot),
            patch("news_live.verify_chat", new=AsyncMock(return_value="ready")) as check,
            patch("news_live.run_monitor", new=AsyncMock()) as monitor,
            patch("news_live.emit") as output,
        ):
            self.assertTrue(await run(options, None))
        check.assert_awaited_once_with(bot, 1234)
        monitor.assert_not_awaited()
        bot.send_message.assert_not_awaited()
        output.assert_called_once_with({"type": "telegram_check", "status": "ready"})

    async def test_unverified_destination_stops_worker(self):
        options = SimpleNamespace(telegram=True, telegram_check=False, telegram_chat_id=1234)
        bot = AsyncMock()
        with (
            patch("news_live.Bot", return_value=bot),
            patch("news_live.verify_chat", new=AsyncMock(return_value="chat_not_private")),
            patch("news_live.run_monitor", new=AsyncMock()) as monitor,
            patch("news_live.emit"),
        ):
            self.assertFalse(await run(options, None))
        monitor.assert_not_awaited()
        bot.send_message.assert_not_awaited()

    async def test_publisher_tracks_remaining_ttl_and_does_not_log_private_details(self):
        from unittest.mock import Mock

        outbox = Mock()
        signal = {"session_id": 77, "id": "test-key", "venue": "okx", "issued_at": 100, "expires_at": 110}
        outbox.claim_send.return_value = signal
        outbox.finish_send.return_value = "sent"
        outbox.claim_update.return_value = None
        publisher = TelegramPublisher(object(), 1234, "test-route", outbox)
        publisher.read_venues = frozenset({"binance"})
        with (
            patch("live_delivery.send_signal", new=AsyncMock(return_value=DeliveryResult("sent", message_id=42))) as send,
            patch("live_delivery.time") as clock,
            patch("live_delivery.emit") as logs,
        ):
            clock.time.side_effect = [102.0, 105.0, 105.0]
            await publisher.flush()
        assert send.await_args is not None
        self.assertIs(send.await_args.args[2]["_read_configured"], False)
        self.assertNotIn("_read_configured", signal)
        logs.assert_called_once_with({
            "type": "telegram_delivery", "status": "sent", "reason": None,
            "queue_ms": 2000, "request_ms": 3000, "ttl_ms": 5000,
        })

    async def test_publisher_sends_to_owner_then_edits_the_same_message_once(self):
        now = time.time()
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "news.sqlite3")
            alert = issue(journal, now)
            publisher = TelegramPublisher(object(), 1234, "owner", journal.telegram)
            with (
                patch("live_delivery.send_signal", new=AsyncMock(return_value=DeliveryResult("sent", message_id=42)))
                as send,
                patch("live_delivery.edit_signal", new=AsyncMock(return_value=DeliveryResult("sent"))) as edit,
                patch("live_delivery.emit"),
            ):
                await publisher.flush()
                assert send.await_args is not None
                self.assertEqual(send.await_args.args[1:3], (1234, alert))
                edit.assert_not_awaited()
                journal.invalidate({"fed": "timeout"}, now + 1)
                await publisher.flush()
                await publisher.flush()
                edit.assert_awaited_once()
                assert edit.await_args is not None
                self.assertEqual(edit.await_args.args[1:3], (1234, 42))
                self.assertEqual(edit.await_args.args[-1], "source_unavailable")
                self.assertEqual(send.await_count, 1)

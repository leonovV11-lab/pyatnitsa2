import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from telegram import Bot
from test_live_signal_chart import candles
from test_live_telegram import CHAT_ID, chat
from test_news_live import release, technical_plan

from live_delivery import TelegramPublisher
from live_session import SessionJournal
from live_session_assistant import SessionAssistant
from live_session_pnl import OkxFills, SessionPnl
from market import Quote
from news_live import LiveJournal, LiveMonitor

STAMP = 1_800_000_015.0
ROUTE = "owner"


class SessionAssistantTests(unittest.IsolatedAsyncioTestCase):
    async def test_owner_onboards_gets_a_real_chart_and_stops_pending_signals(self):
        with TemporaryDirectory() as root, patch("news_live.time.time", return_value=STAMP):
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            fills = Mock(spec=OkxFills)
            fills.report = AsyncMock(return_value=SessionPnl(Decimal("3.5"), Decimal(7), 1, ()))
            assistant = SessionAssistant(sessions, ROUTE, fills, journal.telegram.count_session_sent)
            bot = AsyncMock(spec=Bot)
            bot.send_photo.return_value = SimpleNamespace(message_id=25, chat=chat())
            publisher = TelegramPublisher(bot, CHAT_ID, ROUTE, journal.telegram)
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"])
            monitor = LiveMonitor(None, None, journal, options, publisher=publisher, sessions=sessions,
                                  technical_fee_rate=0.001)
            quotes = AsyncMock(return_value={
                "BTC/USDT": Quote("BTC/USDT", "okx", 99.99, 100, 1, 1, STAMP),
            })
            self.enterContext(patch.object(monitor.market, "quotes", quotes))
            event = journal.observe(release(STAMP))
            assert event is not None
            monitor.listed_news = {(event["id"], event["revision"])}
            candidate = {
                "setup": {"symbol": "BTC/USDT", "reference": 100, "score": 85, "strategy": "fixture", "atr": 2,
                          "stop": 98, "tp1": 104, "tp2": 106, "snapshot_5m_close": STAMP - 15,
                          "event_known_at": STAMP - 1800},
                "market": {"bars_5m": candles()},
            }
            batch = [(event, "BTC/USDT", candidate)]
            await monitor.publish_technical_setups(batch)
            quotes.assert_not_awaited()
            opening = await assistant.handle(1, "/start", as_of=STAMP)
            duration = await assistant.handle(2, "75 USDT", as_of=STAMP)
            custom = await assistant.handle(3, "Своё время", as_of=STAMP)
            ready = await assistant.handle(4, "1ч 25м", as_of=STAMP)
            assert opening is not None and duration is not None and custom is not None and ready is not None
            self.assertIn("Пятница на связи", opening.text)
            self.assertIn("Сколько работаем", duration.text)
            self.assertEqual(duration.keyboard.keyboard[0][0].text, "30м")
            self.assertEqual(duration.keyboard.keyboard[1][0].text, "Своё время")
            self.assertIn("1ч 25м", custom.text)
            self.assertFalse(custom.wake)
            self.assertTrue(ready.wake)

            await monitor.publish_technical_setups(batch)
            bot.send_photo.assert_awaited_once()
            assert bot.send_photo.await_args is not None
            self.assertTrue(bot.send_photo.await_args.kwargs["photo"].input_file_content.startswith(b"\x89PNG"))
            self.assertIn("BTC/USDT", bot.send_photo.await_args.kwargs["caption"])
            self.assertEqual(journal.telegram.count_session_sent(ROUTE, 1), 1)

            active = sessions.active(ROUTE, as_of=STAMP)
            pending = journal.issue_setup(
                event, "okx", "ETH/USDT", technical_plan(STAMP), as_of=STAMP, telegram_route=ROUTE, session=active,
            )
            self.assertIsNotNone(pending)
            stopped = await assistant.handle(5, "/stop", as_of=STAMP + 1)
            assert stopped is not None
            self.assertIn("+3.5000 USDT (+4.67%", stopped.text)
            self.assertIn("непроданных покупок 7.0000 USDT", stopped.text)
            fills.report.assert_awaited_once_with(start=STAMP, end=STAMP + 1)
            self.assertIsNone(journal.telegram.claim_send(ROUTE, STAMP + 1))
            self.assertEqual(journal.telegram.counts(), {"sent": 1, "skipped": 1})
            self.assertIsNone(await assistant.finished(as_of=STAMP + 1))

    async def test_expiry_reports_once_across_restarts_without_inventing_pnl(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            assistant = SessionAssistant(sessions, ROUTE, None, journal.telegram.count_session_sent)
            for index, text in enumerate(("/start", "25,50", "1"), 1):
                await assistant.handle(index, text, as_of=STAMP)
            self.assertIsNone(await assistant.finished(as_of=STAMP + 59))
            result = await assistant.finished(as_of=STAMP + 60)
            assert result is not None
            self.assertIn("PnL недоступен", result.text)
            self.assertNotIn("+0", result.text)
            restarted = SessionAssistant(SessionJournal(journal.connect), ROUTE, None, journal.telegram.count_session_sent)
            self.assertIsNone(await restarted.finished(as_of=STAMP + 61))

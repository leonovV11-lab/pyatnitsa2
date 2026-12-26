import asyncio
import unittest
from dataclasses import replace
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
from live_expectancy import ExecutionExpectancy
from live_session import WALLET_IMPORT_BUTTON, SessionJournal
from live_session_assistant import SessionAssistant
from live_session_pnl import OkxFills, SessionPnl
from live_venue_readers import ReadPermissionRequired, WalletSnapshot
from market import InstrumentRules, MarketError, Quote
from news_live import LiveJournal, LiveMonitor

STAMP = 1_800_000_015.0
ROUTE = "owner"


class SessionAssistantTests(unittest.IsolatedAsyncioTestCase):
    async def test_v3_status_differentiates_inactive_active_and_stopped_with_queue(self):
        with TemporaryDirectory() as root:
            live = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(live.connect)
            counts = Mock(return_value={"created": 4, "sent": 1, "pending": 1, "expired": 1, "unconfirmed": 1})
            assistant = SessionAssistant(sessions, ROUTE, None, live.telegram.count_session_sent, delivery_counts=counts)
            missing = await assistant.handle(1, "/status", as_of=STAMP)
            assert missing is not None
            self.assertIn("Поиск выключен", missing.text)
            for i, step in enumerate(("/start", "OKX, 100 USDT, 1ч", "Нет активов"), 2):
                await assistant.handle(i, step, as_of=STAMP)
            waiting = await assistant.handle(5, "/status", as_of=STAMP)
            assert waiting is not None
            self.assertIn("Начать", waiting.text)
            self.assertIn("Поиск выключен", waiting.text)
            counts.assert_not_called()
            self.assertIsNone(sessions.active(ROUTE, as_of=STAMP))
            with patch("live_session_assistant.emit") as logs:
                await assistant.handle(6, "Начать", as_of=STAMP)
                active = await assistant.handle(7, "/status", as_of=STAMP+5)
            assert active is not None
            self.assertIn("Старт", active.text)
            self.assertIn("создано 4", active.text)
            self.assertIn("Telegram принял 1", active.text)
            self.assertIn("истекло до отправки 1", active.text)
            self.assertIn("не подтверждено 1", active.text)
            counts.assert_called_once_with(ROUTE, 1)
            logs.assert_called_once_with({"type": "session_transition", "before": "confirm", "after": "active"})
            await assistant.handle(8, "/stop", as_of=STAMP+8)
            stopped = await assistant.handle(9, "/status", as_of=STAMP+9)
            assert stopped is not None
            self.assertIn("остановлена", stopped.text)
            self.assertIn("/start", stopped.text)

    async def test_reads_and_imports_wallet_automatically_after_venue_selection(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            snapshot = WalletSnapshot(Decimal("62.12"), (("BTC", Decimal("0.001")),))
            wallet = AsyncMock(return_value=snapshot)
            assistant = SessionAssistant(
                sessions, ROUTE, None, journal.telegram.count_session_sent,
                wallet_readers={"okx": Mock(wallet=wallet)},
            )

            invalid = await assistant.handle(0, "/balance unsupported", as_of=STAMP)
            assert invalid is not None
            self.assertIn("Проверь название биржи", invalid.text)
            wallet.assert_not_awaited()
            shown = await assistant.handle(1, "/balance OKX", as_of=STAMP)
            assert shown is not None
            self.assertIn("62.12 USDT", shown.text)
            self.assertIn("BTC 0.001", shown.text)
            self.assertIsNone(sessions.get(ROUTE, as_of=STAMP))

            await assistant.handle(2, "/start", as_of=STAMP)
            preview = await assistant.handle(3, "OKX", as_of=STAMP)
            assert preview is not None
            self.assertIn("62.12 USDT", preview.text)
            self.assertNotEqual(preview.keyboard.keyboard[0][0].text, WALLET_IMPORT_BUTTON)
            self.assertIsNone(await assistant.handle(3, "OKX", as_of=STAMP))
            draft = sessions.get(ROUTE, as_of=STAMP)
            assert draft is not None
            self.assertEqual(draft.phase, "budget")
            self.assertEqual(draft.available_usdt, snapshot.available_usdt)
            self.assertEqual(draft.starting_holdings, snapshot.holdings)
            await assistant.handle(5, "63", as_of=STAMP)
            self.assertEqual(sessions.get(ROUTE, as_of=STAMP), draft)
            await assistant.handle(6, "30", as_of=STAMP)
            await assistant.handle(7, "12ч", as_of=STAMP)
            ready = sessions.get(ROUTE, as_of=STAMP)
            assert ready is not None
            self.assertEqual(ready.phase, "confirm")
            self.assertEqual(ready.budget, Decimal(30))
            self.assertEqual(ready.duration_seconds, 12 * 3600)

    async def test_funding_assets_are_visible_and_cannot_fund_a_spot_session(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            snapshot = WalletSnapshot(
                Decimal(0), (("ETH", Decimal("0.1")),), funding_holdings=(("USDT", Decimal(150)),),
            )
            wallet = AsyncMock(return_value=snapshot)
            assistant = SessionAssistant(
                sessions, ROUTE, None, journal.telegram.count_session_sent,
                wallet_readers={"okx": Mock(wallet=wallet)},
            )

            await assistant.handle(1, "/start", as_of=STAMP)
            preview = await assistant.handle(2, "OKX, 50 USDT, 1ч", as_of=STAMP)
            assert preview is not None
            self.assertIn("Кошелёк пополнения OKX · USDT 150", preview.text)
            self.assertIn("нет свободных USDT", preview.text)
            draft = sessions.get(ROUTE, as_of=STAMP)
            assert draft is not None
            self.assertEqual(draft.phase, "balance")
            self.assertEqual(draft.starting_holdings, snapshot.holdings)
            self.assertIsNone(draft.budget)
            self.assertIsNone(draft.available_usdt)

    async def test_connected_wallet_constrains_shorthand_without_losing_duration(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            snapshot = WalletSnapshot(Decimal(20), (("ETH", Decimal("0.1")),))
            wallet = AsyncMock(return_value=snapshot)
            assistant = SessionAssistant(
                sessions, ROUTE, None, journal.telegram.count_session_sent,
                wallet_readers={"okx": Mock(wallet=wallet)},
            )

            await assistant.handle(1, "/start", as_of=STAMP)
            rejected = await assistant.handle(2, "OKX, 75 USDT, 1ч", as_of=STAMP)
            assert rejected is not None
            self.assertIn("Бюджет больше указанного остатка", rejected.text)
            draft = sessions.get(ROUTE, as_of=STAMP)
            assert draft is not None
            self.assertEqual((draft.venue, draft.budget, draft.duration_seconds), ("okx", None, 3600))
            self.assertEqual(draft.starting_holdings, snapshot.holdings)

            await assistant.handle(3, "15", as_of=STAMP)
            ready = sessions.get(ROUTE, as_of=STAMP)
            assert ready is not None
            self.assertEqual(ready.phase, "confirm")

    async def test_wallet_read_cannot_reopen_draft_stopped_during_request(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            entered, release = asyncio.Event(), asyncio.Event()

            async def wallet():
                entered.set()
                await release.wait()
                return WalletSnapshot(Decimal(20), (("ETH", Decimal("0.1")),))

            assistant = SessionAssistant(
                sessions, ROUTE, None, journal.telegram.count_session_sent,
                wallet_readers={"okx": Mock(wallet=wallet)},
            )

            await assistant.handle(1, "/start", as_of=STAMP)
            selecting = asyncio.create_task(assistant.handle(2, "OKX", as_of=STAMP))
            async with asyncio.timeout(2):
                await entered.wait()
                await assistant.handle(3, "/stop", as_of=STAMP)
                release.set()
                stale = await selecting
            assert stale is not None
            self.assertIn("Настройки сессии изменились", stale.text)
            self.assertNotIn("ETH 0.1", stale.text)
            draft = sessions.get(ROUTE, as_of=STAMP)
            assert draft is not None
            self.assertEqual(draft.phase, "ended")
            self.assertIsNone(draft.available_usdt)

    async def test_wallet_failure_shows_manual_path_without_recording_a_balance(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            wallet = AsyncMock(side_effect=ReadPermissionRequired("no key details"))
            assistant = SessionAssistant(
                sessions, ROUTE, None, journal.telegram.count_session_sent,
                wallet_readers={"okx": Mock(wallet=wallet)},
            )
            await assistant.handle(1, "/start", as_of=STAMP)
            await assistant.handle(2, "OKX", as_of=STAMP)
            reply = await assistant.handle(3, WALLET_IMPORT_BUTTON, as_of=STAMP)
            assert reply is not None
            self.assertIn("только с разрешением Read", reply.text)
            self.assertNotIn("no key details", reply.text)
            draft = sessions.get(ROUTE, as_of=STAMP)
            assert draft is not None
            self.assertIsNone(draft.available_usdt)
            await assistant.handle(4, "25", as_of=STAMP)
            manual = sessions.get(ROUTE, as_of=STAMP)
            assert manual is not None
            self.assertEqual(manual.phase, "budget")
            self.assertEqual(manual.available_usdt, Decimal(25))

    async def test_typed_venue_requires_verified_market_before_settings_are_saved(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            load_venue = AsyncMock(side_effect=[MarketError("internal adapter failure"), "kraken"])
            assistant = SessionAssistant(
                sessions, ROUTE, None, journal.telegram.count_session_sent, load_venue=load_venue,
            )
            await assistant.handle(1, "/start", as_of=STAMP)
            failed = await assistant.handle(2, "Kraken, 75 USDT, 1ч", as_of=STAMP)
            assert failed is not None
            self.assertFalse(failed.wake)
            self.assertNotIn("internal adapter failure", failed.text)
            state = sessions.get(ROUTE, as_of=STAMP)
            assert state is not None
            self.assertEqual(state.phase, "venue")
            self.assertIsNone(state.venue)
            self.assertIsNone(state.budget)

            saved = await assistant.handle(3, "Kraken, 75 USDT, 1ч", as_of=STAMP)
            assert saved is not None
            self.assertFalse(saved.wake)
            draft = sessions.get(ROUTE, as_of=STAMP)
            assert draft is not None
            self.assertEqual(draft.venue, "kraken")
            self.assertEqual(draft.budget, Decimal(75))
            self.assertEqual(draft.duration_seconds, 3600)
            self.assertEqual(draft.phase, "holdings")
            self.assertIsNone(sessions.active(ROUTE, as_of=STAMP))
            self.assertEqual([attempt.args[0].casefold() for attempt in load_venue.await_args_list], ["kraken"] * 2)

            confirmed = await assistant.handle(4, "Нет активов", as_of=STAMP)
            assert confirmed is not None
            self.assertFalse(confirmed.wake)
            self.assertIsNone(sessions.active(ROUTE, as_of=STAMP))
            started = await assistant.handle(5, "Начать", as_of=STAMP)
            assert started is not None
            self.assertTrue(started.wake)
            live = sessions.active(ROUTE, as_of=STAMP)
            assert live is not None
            self.assertEqual(live.venue, "kraken")
            self.assertEqual(live.ends_at, STAMP + 3600)

    async def test_pending_custom_venue_can_be_reverified_after_restart(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            sessions.enable_venue("kraken")
            for index, value in enumerate(("/start", "Kraken, 75 USDT, 1ч", "Нет активов"), 1):
                sessions.handle(ROUTE, index, value, as_of=STAMP)

            restarted = SessionJournal(journal.connect)
            load_venue = AsyncMock(return_value="kraken")
            assistant = SessionAssistant(
                restarted, ROUTE, None, journal.telegram.count_session_sent, load_venue=load_venue,
            )
            await assistant.handle(4, "/status", as_of=STAMP)
            load_venue.assert_not_awaited()
            self.assertIsNone(restarted.active(ROUTE, as_of=STAMP))

            # Reverification takes two seconds. The session cannot be visible
            # at the time the command was received or while the venue is loading.
            clock = SimpleNamespace(monotonic=Mock(side_effect=(100.0, 102.0)))
            with patch("live_session_assistant.time", clock):
                started = await assistant.handle(5, "Начать", as_of=STAMP)
            assert started is not None
            self.assertTrue(started.wake)
            load_venue.assert_awaited_once_with("kraken")
            self.assertIsNone(restarted.active(ROUTE, as_of=STAMP))
            self.assertIsNone(restarted.active(ROUTE, as_of=STAMP + 1))
            live = restarted.active(ROUTE, as_of=STAMP + 2)
            assert live is not None
            self.assertEqual(live.started_at, STAMP + 2)
            self.assertEqual(live.ends_at, STAMP + 2 + 3600)
            self.assertEqual(live.venue, "kraken")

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
            chosen = await assistant.handle(2, "OKX", as_of=STAMP)
            allocation = await assistant.handle(3, "100 USDT", as_of=STAMP)
            duration = await assistant.handle(4, "75 USDT", as_of=STAMP)
            custom = await assistant.handle(5, "Своё время", as_of=STAMP)
            holdings = await assistant.handle(6, "1ч 25м", as_of=STAMP)
            pending_start = await assistant.handle(7, "Нет активов", as_of=STAMP)
            await monitor.publish_technical_setups(batch)
            quotes.assert_not_awaited()
            bot.send_photo.assert_not_awaited()
            bot.send_message.assert_not_awaited()
            self.assertIsNone(sessions.active(ROUTE, as_of=STAMP))
            ready = await assistant.handle(8, "Начать", as_of=STAMP)
            assert opening is not None and duration is not None and custom is not None
            assert chosen is not None and pending_start is not None and ready is not None
            assert holdings is not None and allocation is not None
            self.assertIn("Какая крипта", holdings.text)
            self.assertEqual(holdings.keyboard.keyboard[0][0].text, "Нет активов")
            self.assertIn("Пятница на связи", opening.text)
            self.assertIn("Поиск сигналов начнётся после подтверждения кнопкой «Начать».", opening.text)
            self.assertEqual(opening.keyboard.keyboard[0][0].text, "OKX")
            self.assertIn("Сколько свободных USDT", chosen.text)
            self.assertIn("Сколько USDT выделяешь", allocation.text)
            self.assertIn("Сколько работаем", duration.text)
            self.assertEqual(duration.keyboard.keyboard[0][0].text, "30м")
            self.assertEqual(duration.keyboard.keyboard[1][0].text, "Своё время")
            self.assertIn("1ч 25м", custom.text)
            self.assertFalse(custom.wake)
            self.assertFalse(pending_start.wake)
            self.assertEqual(pending_start.keyboard.keyboard[0][0].text, "Начать")
            self.assertTrue(ready.wake)
            self.assertTrue({"/week", "/day", "/12h"} <= {
                button.text for row in ready.keyboard.keyboard for button in row
            })

            expensive = InstrumentRules("okx", "BTC/USDT", "BTC-USDT", "BTC", "USDT", Decimal("0.01"),
                                        Decimal("0.001"), Decimal("0.001"), None, min_notional=Decimal(20))
            with patch.object(monitor.market, "instrument_rules", new=AsyncMock(return_value=expensive)):
                await monitor.publish_technical_setups(batch)
                bot.send_photo.assert_not_awaited()
                self.assertEqual(journal.telegram.count_session_sent(ROUTE, 1), 0)
            affordable = replace(expensive, min_notional=Decimal(5))
            with patch.object(monitor.market, "instrument_rules", new=AsyncMock(return_value=affordable)):
                count, message = await monitor.publish_technical_setups(batch)
                self.assertEqual(count, 0)
                self.assertIn("наблюдение", message)
                bot.send_photo.assert_not_awaited()
                with patch.object(monitor, "technical_history", return_value={
                    ("BTC/USDT", "fed", "fixture"): ExecutionExpectancy(50, 50, 26, 0.8, 0.2, "supported"),
                }):
                    await monitor.publish_technical_setups(batch)
            bot.send_photo.assert_awaited_once()
            assert bot.send_photo.await_args is not None
            self.assertTrue(bot.send_photo.await_args.kwargs["photo"].input_file_content.startswith(b"\x89PNG"))
            self.assertIn("BTC/USDT", bot.send_photo.await_args.kwargs["caption"])
            self.assertEqual(journal.telegram.count_session_sent(ROUTE, 1), 1)

            active = sessions.active(ROUTE, as_of=STAMP)
            assert active is not None
            self.assertEqual(active.available_usdt, Decimal(100))
            self.assertEqual(active.budget, Decimal(75))
            pending = journal.issue_setup(
                event, "okx", "ETH/USDT", technical_plan(STAMP), as_of=STAMP, telegram_route=ROUTE, session=active,
            )
            self.assertIsNotNone(pending)
            stopped = await assistant.handle(9, "/stop", as_of=STAMP + 1)
            assert stopped is not None
            self.assertTrue({"/week", "/day", "/12h"} <= {
                button.text for row in stopped.keyboard.keyboard for button in row
            })
            self.assertIn("включая сделки вне карточек", stopped.text)
            self.assertIn("открытых позиций в этот PnL не входит", stopped.text)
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
            for index, text in enumerate(("/start", "OKX", "60", "25,50", "1", "Нет", "Начать"), 1):
                await assistant.handle(index, text, as_of=STAMP)
            self.assertIsNone(await assistant.finished(as_of=STAMP + 59))
            result = await assistant.finished(as_of=STAMP + 60)
            assert result is not None
            self.assertIn("PnL недоступен", result.text)
            self.assertNotIn("+0", result.text)
            restarted = SessionAssistant(SessionJournal(journal.connect), ROUTE, None, journal.telegram.count_session_sent)
            self.assertIsNone(await restarted.finished(as_of=STAMP + 61))

    async def test_twelve_hour_command_selects_earlier_session_explicitly(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            window_report = Mock(return_value="Итог окна")
            assistant = SessionAssistant(
                sessions, ROUTE, None, journal.telegram.count_session_sent, window_report=window_report,
            )
            for index, text in enumerate(("/start", "OKX, 75 USDT, 1", "Нет", "Начать"), 1):
                await assistant.handle(index, text, as_of=STAMP)
            older = sessions.reportable(ROUTE, as_of=STAMP)
            assert older is not None
            for index, text in enumerate(("/start", "Binance, 120 USDT, 1", "Нет", "Начать"), 5):
                await assistant.handle(index, text, as_of=STAMP + 60)
            result = await assistant.handle(21, f"/12h {older.id}", as_of=STAMP + 62)
            assert result is not None
            self.assertEqual(result.text, "Итог окна")
            selected = sessions.reportable(ROUTE, as_of=STAMP + 62, session_id=older.id)
            window_report.assert_called_once_with(selected, as_of=STAMP + 62)
            self.assertIn(("/day", "/12h", "/stop"), tuple(tuple(button.text for button in row)
                                                            for row in result.keyboard.keyboard))

    async def test_old_session_report_uses_its_venue_and_can_include_position_summary(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            okx = Mock(spec=OkxFills)
            binance = Mock(spec=OkxFills)
            empty = SessionPnl(Decimal(0), Decimal(0), 0, ())
            okx.report = AsyncMock(return_value=empty)
            binance.report = AsyncMock(return_value=empty)
            assistant = SessionAssistant(
                sessions, ROUTE, {"okx": okx, "binance": binance}, journal.telegram.count_session_sent,
                position_report=lambda session: f"Открытые позиции {session.venue}",
            )
            for index, text in enumerate(("/start", "Binance, 75 USDT, 1", "Нет", "Начать"), 1):
                await assistant.handle(index, text, as_of=STAMP)
            for index, text in enumerate(("/start", "OKX, 75 USDT, 2", "Нет", "Начать"), 5):
                await assistant.handle(index, text, as_of=STAMP + 60)
            report = await assistant.finished(as_of=STAMP + 61)
            assert report is not None
            self.assertIn("Binance", report.text)
            self.assertIn("Открытые позиции binance", report.text)
            okx.report.assert_not_awaited()
            binance.report.assert_awaited_once_with(start=STAMP, end=STAMP + 60)

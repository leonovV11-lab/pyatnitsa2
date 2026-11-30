import time
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from test_news_live import release, technical_plan

from live_execution_ledger import ExecutionLedger, Fill
from live_position_ops import PositionOperations, _fixed, _modeled_size
from live_session import SessionJournal
from live_telegram import DeliveryResult
from live_venue_readers import BinanceVenueReader
from market import InstrumentRules, Market, MarketError, OrderBook
from news_live import LiveJournal, LiveMonitor


def start_session(journal, venue, first, now, *, holdings="Нет активов"):
    journal.handle("owner", first, "/start", as_of=now)
    journal.handle("owner", first + 1, f"{venue}, 100 USDT, 20м", as_of=now)
    journal.handle("owner", first + 2, holdings, as_of=now)
    journal.handle("owner", first + 3, "Начать", as_of=now)
    active = journal.active("owner", as_of=now)
    assert active is not None
    return active


class PositionOperationsTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_order_confirmation_links_purchase_and_exit_after_switching_venues(self):
        now = time.time()
        with TemporaryDirectory() as folder:
            live = LiveJournal(Path(folder) / "live.sqlite3")
            sessions = SessionJournal(live.connect)
            current = start_session(sessions, "Binance", 1, now)
            event = live.observe(release(now))
            assert event is not None
            card = live.issue_setup(event, "binance", "BTC/USDT", technical_plan(now), as_of=now,
                                    telegram_route="owner", session=current)
            assert card is not None
            live.telegram.claim_send("owner", now)
            live.telegram.finish_send(card["id"], DeliveryResult("sent", message_id=9), now)
            ledger = ExecutionLedger(live.connect)
            reader = Mock(spec=BinanceVenueReader, account="binance-account")
            buy = Fill("1", "11", "buy", Decimal(1), Decimal(100), Decimal("-0.1"), "USDT", now + 1)
            sell = Fill("2", "12", "sell", Decimal(1), Decimal(103), Decimal("-0.1"), "USDT", now + 70)
            reader.read = AsyncMock(side_effect=[[buy, sell], [buy], [sell], [sell]])
            ops = PositionOperations(ledger, sessions, "owner", {}, {"binance": reader}, live.setup_current)
            signal = card["id"]

            missing = await ops.callback(f"ps:b:{signal}", 8)
            assert missing is not None
            self.assertFalse(missing.choices)
            reader.read.assert_not_awaited()
            choice = await ops.callback(f"ps:b:{signal}", 9)
            assert choice is not None
            self.assertEqual(choice.choices[0][1], f"ps:b:{signal}:11")
            confirmed = await ops.callback(choice.choices[0][1], 10)
            assert confirmed is not None
            self.assertIn("Исполнение связано", confirmed.text)
            self.assertEqual(len(ledger.open_positions("owner")), 1)

            sessions.handle("owner", 5, "/stop", as_of=now + 2)
            following = start_session(sessions, "OKX", 6, now + 3)
            sell_choice = await ops.callback(f"ps:s:{signal}", 9)
            assert sell_choice is not None
            closed = await ops.callback(sell_choice.choices[0][1], 11)
            assert closed is not None
            self.assertIn("закрыта", closed.text)
            self.assertFalse(ledger.open_positions("owner"))
            self.assertIn("+2.8", ops.report(current))
            self.assertIn("Привязано входов 0/0", ops.report(following))

    async def test_scan_follows_okx_binance_okx_across_confirmed_sessions(self):
        now = time.time()
        with TemporaryDirectory() as folder:
            journal = LiveJournal(Path(folder) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            publisher = SimpleNamespace(route="owner")
            markets = {venue: Market(None, venue) for venue in ("okx", "binance")}
            monitor = LiveMonitor(
                None, None, journal, SimpleNamespace(venue="okx", symbols=["BTC/USDT"], team=False, budget=None),
                publisher=publisher, sessions=sessions, markets=markets,
            )
            records = []

            async def scan():
                records.append((monitor.venue, monitor.market, monitor.scan_market.market))
                return ("BTC/USDT",)

            with (
                patch.object(monitor, "refresh_sources", new=AsyncMock(return_value=([], {}, set()))),
                patch("news_live.fetch_discovery_news", new=AsyncMock(return_value=([], {}))),
                patch.object(monitor, "refresh_recorded_history", return_value=[]),
                patch.object(monitor, "scan_symbols", side_effect=scan),
                patch("news_live.emit"),
            ):
                await monitor.scan_once()
                for index, venue in enumerate(("OKX", "Binance", "OKX")):
                    first = index * 5 + 1
                    start_session(sessions, venue, first, now)
                    await monitor.scan_once()
                    sessions.handle("owner", first + 4, "/stop", as_of=now)

            self.assertEqual([venue for venue, _, _ in records], ["okx", "binance", "okx"])
            self.assertTrue(all(market is markets[venue] is cache_market for venue, market, cache_market in records))

    async def test_recheck_highlights_starting_holdings_without_creating_an_execution(self):
        now = time.time()
        with TemporaryDirectory() as folder:
            live = LiveJournal(Path(folder) / "live.sqlite3")
            sessions = SessionJournal(live.connect)
            active = start_session(sessions, "OKX", 1, now, holdings="BTC 0,002, ETH")
            event = live.observe(release(now))
            assert event is not None
            card = live.issue_setup(
                event, "okx", "BTC/USDT", technical_plan(now), as_of=now, telegram_route="owner", session=active,
            )
            assert card is not None
            live.telegram.claim_send("owner", now)
            live.telegram.finish_send(card["id"], DeliveryResult("sent", message_id=9), now)
            market = Market(None, "okx")
            rules = InstrumentRules("okx", "BTC/USDT", "BTC-USDT", "BTC", "USDT", Decimal("0.01"),
                                    Decimal("0.001"), Decimal("0.001"), None)
            book = OrderBook("BTC/USDT", "okx", ((Decimal("99.99"), Decimal(3)),),
                             ((Decimal(str(card["plan"]["entry_max"])), Decimal(3)),), now, now)
            ledger = ExecutionLedger(live.connect)
            ops = PositionOperations(ledger, sessions, "owner", {"okx": market}, {}, live.setup_current)
            with (
                patch.object(market, "instrument_rules", new=AsyncMock(return_value=rules)),
                patch.object(market, "depth", new=AsyncMock(return_value=book)),
            ):
                reply = await ops.callback(f"ps:r:{card['id']}", 9)
            assert reply is not None
            self.assertIn("ты указал BTC 0.002", reply.text)
            self.assertEqual(ledger.positions("owner"), [])

    def test_order_plan_respects_tick_minimum_and_actual_depth(self):
        rules = InstrumentRules("okx", "BTC/USDT", "BTC-USDT", "BTC", "USDT", Decimal("0.5"),
                                Decimal("0.1"), Decimal("0.1"), None, min_notional=Decimal(5))
        book = OrderBook("BTC/USDT", "okx", ((Decimal("99.5"), Decimal(1)),),
                         ((Decimal(100), Decimal("0.2")), (Decimal("100.5"), Decimal("0.8"))),
                         time.time(), None)
        plan = {"entry_min": 99, "entry_max": 100.49, "stop": 97.4, "tp1": 103, "tp2": 106,
                "fee_rate": 0.001, "extra_cost_per_side": 0.001}
        self.assertEqual(_modeled_size(rules, book, plan, spendable=Decimal(100), risk=Decimal(10)),
                         (Decimal(100), Decimal("0.2"), Decimal(100)))
        with self.assertRaises(MarketError):
            _modeled_size(rules, book, plan, spendable=Decimal(4), risk=Decimal(10))
        self.assertEqual(_fixed(Decimal("0.01234567891")), "0.01234567891")

    def test_two_checks_do_not_reserve_the_same_available_money(self):
        now = time.time()
        with TemporaryDirectory() as folder:
            journal = LiveJournal(Path(folder) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            ops = PositionOperations(ExecutionLedger(journal.connect), sessions, "owner", {}, {}, journal.setup_current)
            rules = InstrumentRules("okx", "BTC/USDT", "BTC-USDT", "BTC", "USDT", Decimal("0.5"),
                                    Decimal("0.1"), Decimal("0.1"), None)
            book = OrderBook("BTC/USDT", "okx", ((Decimal("99.5"), Decimal(1)),), ((Decimal(100), Decimal(1)),),
                             now, None)
            plan = {"entry_min": 99, "entry_max": 100, "stop": 97, "tp1": 103, "tp2": 106,
                    "fee_rate": 0.001, "extra_cost_per_side": 0.001}
            first = {"id": "first", "expires_at": now + 30, "plan": plan}
            second = {**first, "id": "second"}
            arguments = (1, Decimal(350), rules, book, Decimal(65), Decimal(1), Decimal(0), Decimal(0))
            result = ops._reserve(first, *arguments)
            self.assertEqual(result[1], Decimal("0.6"))
            self.assertEqual(ops._reserve(first, *arguments), result)
            with self.assertRaises(MarketError):
                ops._reserve(second, *arguments)

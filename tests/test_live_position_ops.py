import time
import unittest
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from test_news_live import release, technical_plan

from live_account_risk import AccountScope
from live_checked_plan import CheckedPlan
from live_execution_ledger import (
    ExecutionLedger,
    Fill,
    OrderState,
    PositionError,
    VerifiedAccount,
)
from live_position_ops import PositionOperations, _fixed, _modeled_size
from live_session import SessionJournal
from live_session_pnl import FillHistoryUnavailable
from live_telegram import DeliveryResult
from live_venue_readers import BinanceVenueReader, OkxVenueReader
from market import InstrumentRules, Market, MarketError, OrderBook, Quote
from news_live import LiveJournal, LiveMonitor


def start_session(journal, venue, first, now, *, holdings="Нет активов", budget=100):
    journal.handle("owner", first, "/start", as_of=now)
    journal.handle("owner", first + 1, f"{venue}, {budget} USDT, 20м", as_of=now)
    journal.handle("owner", first + 2, holdings, as_of=now)
    journal.handle("owner", first + 3, "Начать", as_of=now)
    active = journal.active("owner", as_of=now)
    assert active is not None
    return active


class BuyDiscoveryTests(unittest.IsolatedAsyncioTestCase):
    def make_case(self, folder, now):
        live = LiveJournal(Path(folder) / "live.sqlite3")
        sessions = SessionJournal(live.connect)
        active = start_session(sessions, "OKX", 1, now)
        ledger = ExecutionLedger(live.connect)
        reader = Mock(spec=OkxVenueReader)
        reader.verified_account = AsyncMock(
            return_value=VerifiedAccount("okx", "okx-key", "uid:" + "a" * 64),
        )
        ops = PositionOperations(ledger, sessions, "owner", {}, {"okx": reader}, live.setup_current)
        return live, sessions, active, ledger, reader, ops

    def send_card(self, live, session, issued_at, *, message_id=9):
        release_item = replace(release(issued_at), id=f"release-{message_id}")
        event = live.observe(release_item)
        assert event is not None
        card = live.issue_setup(event, "okx", "BTC/USDT", technical_plan(issued_at),
                                as_of=issued_at, telegram_route="owner", session=session)
        assert card is not None
        live.telegram.claim_send("owner", issued_at)
        live.telegram.finish_send(card["id"], DeliveryResult("sent", message_id=message_id), issued_at + 2)
        return card

    def set_purchases(self, reader, now, *purchases):
        async def read(symbol, *, start, order=None, end=None):
            self.assertEqual(symbol, "BTC/USDT")
            return [
                fill for fill, _ in purchases
                if fill.stamp >= start and (order is None or fill.order == order)
                and (end is None or fill.stamp <= end)
            ]

        states = {
            fill.order: OrderState(fill.order, "buy", Decimal(0), True, now,
                                   fill.quantity, created_at=created)
            for fill, created in purchases
        }
        reader.read = AsyncMock(side_effect=read)
        reader.order_state = AsyncMock(side_effect=lambda symbol, order: states[order])

    async def test_reconcile_links_confirmed_purchase_and_replies_once_after_restart(self):
        now = int(time.time()) - 8
        with TemporaryDirectory() as folder:
            live, sessions, active, ledger, reader, ops = self.make_case(folder, now)
            card = self.send_card(live, active, now)
            buy = Fill("1", "11", "buy", Decimal("0.2"), Decimal(100), Decimal(0), "", now + 4)
            self.set_purchases(reader, now + 8, (buy, now + 3))

            await ops._reconcile_venue("okx", reader)

            self.assertEqual(ledger.orders("owner", card["id"]), [("11", "buy")])
            self.assertEqual(ops.notices.health("owner"), {"pending": 1})
            notice = ops.notices.claim("owner", as_of=time.time())
            assert notice is not None
            self.assertEqual(notice.payload["reply_to"], 9)
            message = notice.payload["text"].casefold()
            self.assertIn("вижу покупку", message)
            self.assertIn("жду продажу", message)
            ops.notices.complete("owner", notice, "sent", as_of=time.time())

            restarted = PositionOperations(ExecutionLedger(live.connect), sessions, "owner", {},
                                           {"okx": reader}, live.setup_current)
            await restarted._reconcile_venue("okx", reader)

            self.assertEqual(restarted.notices.health("owner"), {"sent": 1})
            self.assertEqual(ledger.orders("owner", card["id"]), [("11", "buy")])

    async def test_reconcile_does_not_link_stale_out_of_band_or_skipped_purchases(self):
        now = int(time.time()) - 75
        for label, created_at, fill_at, price in (
            ("placed_before_delivery", now + 1, now + 4, Decimal(100)),
            ("filled_at_expiry", now + 3, now + 60, Decimal(100)),
            ("price_above_entry", now + 3, now + 4, Decimal("100.01")),
            ("skipped", now + 3, now + 4, Decimal(100)),
            ("cancelled", now + 3, now + 4, Decimal(100)),
        ):
            with self.subTest(case=label), TemporaryDirectory() as folder:
                live, _, active, ledger, reader, ops = self.make_case(folder, now)
                card = self.send_card(live, active, now)
                if label == "skipped":
                    await ops.callback(f"ps:k:{card['id']}", 9)
                elif label == "cancelled":
                    cancelled, = live.invalidate({"fed": "ok"}, now + 2.5, listed=set())
                    self.assertEqual(cancelled["status"], "cancelled")
                buy = Fill("1", "11", "buy", Decimal("0.2"), price, Decimal(0), "", fill_at)
                self.set_purchases(reader, now + 75, (buy, created_at))

                await ops._reconcile_venue("okx", reader)

                self.assertEqual(ledger.orders("owner", card["id"]), [])

    async def test_reconcile_does_not_guess_between_matching_cards_or_orders(self):
        now = int(time.time()) - 8
        for second_card in (False, True):
            with self.subTest(second_card=second_card), TemporaryDirectory() as folder:
                live, _, active, ledger, reader, ops = self.make_case(folder, now)
                first = self.send_card(live, active, now)
                buy = Fill("1", "11", "buy", Decimal("0.2"), Decimal(100), Decimal(0), "", now + 5)
                if second_card:
                    second = self.send_card(live, active, now + 1, message_id=10)
                    self.set_purchases(reader, now + 8, (buy, now + 4))
                    expected_choices = {f"ps:b:{card['id']}:11" for card in (first, second)}
                    expected_notices = 1
                else:
                    other = replace(buy, id="2", order="12")
                    self.set_purchases(reader, now + 8, (buy, now + 4), (other, now + 4))
                    expected_choices = {f"ps:b:{first['id']}:{order}" for order in ("11", "12")}
                    expected_notices = 2

                await ops._reconcile_venue("okx", reader)
                await ops._reconcile_venue("okx", reader)

                self.assertEqual(ledger.open_positions("owner"), [])
                self.assertEqual(ops.notices.health("owner"), {"pending": expected_notices})
                choices = set()
                for _ in range(expected_notices):
                    notice = ops.notices.claim("owner", as_of=time.time())
                    assert notice is not None
                    choices.update(callback for _, callback in notice.payload["choices"])
                self.assertEqual(choices, expected_choices)

    async def test_unavailable_second_order_does_not_make_first_purchase_unique(self):
        now = int(time.time()) - 8
        with TemporaryDirectory() as folder:
            live, _, active, ledger, reader, ops = self.make_case(folder, now)
            card = self.send_card(live, active, now)
            buy = Fill("1", "11", "buy", Decimal("0.2"), Decimal(100), Decimal(0), "", now + 5)
            other = replace(buy, id="2", order="12")
            self.set_purchases(reader, now + 8, (buy, now + 4), (other, now + 4))
            resolve = reader.order_state.side_effect

            def state_for(symbol, order):
                if order == "12":
                    raise FillHistoryUnavailable("Order details temporarily unavailable")
                return resolve(symbol, order)

            reader.order_state.side_effect = state_for
            await ops._reconcile_venue("okx", reader)

            self.assertEqual(ledger.orders("owner", card["id"]), [])



class ExitNoticeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = int(time.time()) - 15
        folder = self.enterContext(TemporaryDirectory())
        self.live = LiveJournal(Path(folder) / "live.sqlite3")
        self.sessions = SessionJournal(self.live.connect)
        self.session = start_session(self.sessions, "OKX", 1, self.now)
        event = self.live.observe(release(self.now))
        assert event is not None
        card = self.live.issue_setup(event, "okx", "BTC/USDT", technical_plan(self.now),
                                     as_of=self.now, telegram_route="owner", session=self.session)
        assert card is not None
        self.signal = card["id"]
        self.live.telegram.claim_send("owner", self.now)
        self.live.telegram.finish_send(self.signal, DeliveryResult("sent", message_id=9), self.now + 1)
        self.market = Market(None, "okx")
        self.ledger = ExecutionLedger(self.live.connect)
        self.ops = self.operations()
        buy = Fill("1", "11", "buy", Decimal("0.2"), Decimal(100), Decimal(0), "", self.now + 2)
        self.ledger.bind("owner", self.signal, self.session.id, "okx", "BTC/USDT", "acct", "buy", [buy])

    def operations(self):
        return PositionOperations(self.ledger, self.sessions, "owner", {"okx": self.market}, {},
                                  self.live.setup_current)

    def quote(self, bid, observed_at=None):
        return {"BTC/USDT": Quote("BTC/USDT", "okx", bid, bid + 0.01, 3, 3, observed_at or time.time())}

    def confirm_plan(self):
        plan = CheckedPlan(
            price=Decimal(100), quantity=Decimal("0.2"), average_price=Decimal(100), stop=Decimal(98),
            tp1=Decimal(103), tp2=Decimal(105), tp1_quantity=Decimal("0.1"), tp2_quantity=Decimal("0.1"),
            worst_bid=Decimal("99.99"), worst_ask=Decimal(100), fee_rate=Decimal("0.002"),
            notional_with_cost=Decimal("20.04"), stressed_loss=Decimal("0.48"),
            stressed_reward=Decimal("0.75"), stressed_ratio=Decimal("1.56"),
        )
        with closing(self.live.connect()) as db, db:
            version = self.ops.risk.save_plan(db, "owner", self.signal, plan, self.now)
        self.ops.risk.mark_shown("owner", self.signal, version, self.now + 1)

    def sell(self, amount, *, price=104):
        fill = Fill("2", "12", "sell", Decimal(amount), Decimal(price), Decimal(0), "", self.now + 4)
        self.ledger.bind("owner", self.signal, self.session.id, "okx", "BTC/USDT", "acct", "sell", [fill])

    async def watch(self, bid, *, ops=None, observed_at=None):
        ops = ops or self.ops
        with (
            patch("live_position_ops.load_fresh_quotes", new=AsyncMock(return_value=self.quote(bid, observed_at))),
            patch.object(ops, "_mark_position", new=AsyncMock()),
        ):
            await ops._watch_prices_once()

    async def test_direct_crossing_sends_only_second_target_and_restart_cannot_send_first(self):
        self.sessions.handle("owner", 5, "/stop", as_of=self.now + 3)
        await self.watch(106)

        notice = self.ops.notices.claim("owner", as_of=time.time())
        assert notice is not None
        self.assertTrue(notice.identity.endswith(":tp2"))
        self.assertEqual(notice.payload["reply_to"], 9)
        self.assertIn("BTC/USDT · OKX · Вторая цель 105 USDT", notice.payload["text"])
        self.assertIn("Лучшая цена в стакане для продажи 106 USDT", notice.payload["text"])
        self.assertIn("ручную продажу остатка 0.2 BTC", notice.payload["text"])
        self.ops.notices.complete("owner", notice, "sent", as_of=time.time())

        restarted = self.operations()
        await self.watch(104, ops=restarted)
        await self.watch(106, ops=restarted)
        self.assertEqual(restarted.notices.health("owner"), {"sent": 1})
        self.assertEqual(self.ledger.orders("owner", self.signal), [("11", "buy")])

    async def test_second_target_supersedes_prepared_first_notice_after_partial_sale(self):
        self.confirm_plan()
        await self.watch(104)
        first = self.ops.notices.claim("owner", as_of=time.time())
        assert first is not None
        self.assertTrue(first.identity.endswith(":tp1"))
        self.assertIn("По плану осталось продать 0.1 BTC", first.payload["text"])
        self.sell("0.1")

        await self.watch(106)

        self.assertFalse(self.ops.notices.mark_sending("owner", first, as_of=time.time()))
        replacement = self.ops.notices.claim("owner", as_of=time.time())
        assert replacement is not None
        self.assertTrue(replacement.identity.endswith(":tp2"))
        self.assertIn("остаток позиции 0.1 BTC", replacement.payload["text"])

    async def test_first_target_accounts_for_a_sale_confirmed_during_quote_lookup(self):
        self.confirm_plan()

        async def quotes(*_args):
            self.sell("0.03")
            return self.quote(104)

        with (
            patch("live_position_ops.load_fresh_quotes", new=AsyncMock(side_effect=quotes)),
            patch.object(self.ops, "_mark_position", new=AsyncMock()),
        ):
            await self.ops._watch_prices_once()

        notice = self.ops.notices.claim("owner", as_of=time.time())
        assert notice is not None
        self.assertIn("остаток позиции 0.17 BTC", notice.payload["text"])
        self.assertIn("По плану осталось продать 0.07 BTC", notice.payload["text"])

    async def test_stale_bid_does_not_trigger_stop_and_unchecked_first_target_has_no_size(self):
        await self.watch(97, observed_at=self.now - 100)
        self.assertEqual(self.ops.notices.health("owner"), {})
        await self.watch(104)

        first = self.ops.notices.claim("owner", as_of=time.time())
        assert first is not None
        self.assertIn("Точный объём первой цели недоступен", first.payload["text"])

        await self.watch(97)
        stop = self.ops.notices.claim("owner", as_of=time.time())
        assert stop is not None
        self.assertTrue(stop.identity.endswith(":stop"))
        self.assertIn("Стоп 98 USDT", stop.payload["text"])
        self.assertIn("Лучшая цена в стакане для продажи 97 USDT", stop.payload["text"])
        self.assertEqual(stop.payload["exit_signal"], self.signal)
        self.assertEqual(stop.payload["exit_level"], "stop")
        self.assertEqual(Decimal(stop.payload["exit_reference_bid"]), Decimal(97))
        self.assertGreaterEqual(stop.payload["exit_quote_at"], self.now)
        self.assertEqual(self.ledger.orders("owner", self.signal), [("11", "buy")])


class PositionOperationsTests(unittest.IsolatedAsyncioTestCase):
    def test_scan_status_only_shows_current_session_result(self):
        now = time.time()
        with TemporaryDirectory() as folder:
            live = LiveJournal(Path(folder) / "live.sqlite3")
            sessions = SessionJournal(live.connect)
            ledger = ExecutionLedger(live.connect)
            operations = PositionOperations(ledger, sessions, "owner", {}, {}, live.setup_current)
            active = start_session(sessions, "OKX", 1, now)
            summary = "Графики: проверено 64, прошло фильтры 0. Новостных событий: 0."
            self.assertIn("Результат проверки рынка для этой сессии ещё недоступен.", operations.status())
            operations.scan_summary = (active.id, summary)
            self.assertIn(summary, operations.status())

            sessions.handle("owner", 5, "/stop", as_of=now)
            self.assertNotIn(summary, operations.status())
            start_session(sessions, "OKX", 6, now)
            self.assertNotIn(summary, operations.status())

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
            reader.verified_account = AsyncMock(
                return_value=VerifiedAccount("binance", "binance-account", "uid:" + "a" * 64),
            )
            buy = Fill("1", "11", "buy", Decimal(1), Decimal(100), Decimal("-0.1"), "USDT", now + 1)
            sell = Fill("2", "12", "sell", Decimal(1), Decimal(103), Decimal("-0.1"), "USDT", now + 70)
            reader.read = AsyncMock(side_effect=[[buy, sell], [buy], [sell], [sell]])
            reader.order_state = AsyncMock(side_effect=[
                OrderState("11", "buy", Decimal(0), True, now, Decimal(1)),
                OrderState("12", "sell", Decimal(0), True, now, Decimal(1)),
            ])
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
            with patch("live_position_ops.time.time", return_value=now + 71):
                ended = sessions.reportable("owner", as_of=now + 71, session_id=current.id)
                assert ended is not None
                self.assertIn("После срока сессии · реализовано +2.8 USDT", ops.report(ended))
                self.assertIn("доставлено 0 · привязано 0", ops.report(following))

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
        book = OrderBook("BTC/USDT", "okx", ((Decimal("99.75"), Decimal(1)),),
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
            active = start_session(sessions, "OKX", 1, now, budget=350)
            scope = AccountScope("owner", "okx", "uid:" + "b" * 64)
            ops = PositionOperations(ExecutionLedger(journal.connect), sessions, "owner", {}, {}, lambda *_: True)
            rules = InstrumentRules("okx", "BTC/USDT", "BTC-USDT", "BTC", "USDT", Decimal("0.5"),
                                    Decimal("0.1"), Decimal("0.1"), None)
            book = OrderBook("BTC/USDT", "okx", ((Decimal("99.75"), Decimal(1)),), ((Decimal(100), Decimal(1)),),
                             now, None)
            plan = {"entry_min": 99, "entry_max": 100, "stop": 97, "tp1": 103, "tp2": 106,
                    "fee_rate": 0.001, "extra_cost_per_side": 0.001}
            first = {"id": "first", "expires_at": now + 30, "plan": plan}
            second = {**first, "id": "second"}
            arguments = (active, scope, rules, book, plan, Decimal(65), {"USDT": Decimal(1)}, now)
            model, version, usage = ops._reserve(first, *arguments)
            self.assertEqual(model.quantity, Decimal("0.6"))
            self.assertEqual(ops._reserve(first, *arguments), (model, version, usage))
            with self.assertRaises(MarketError):
                ops._reserve(second, *arguments)

    def test_replacement_session_reuses_daily_capital_and_counts_older_reservations(self):
        now = 1_800_000_015.0
        with TemporaryDirectory() as folder, patch("live_position_ops.time.time", return_value=now):
            journal = LiveJournal(Path(folder) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            active = start_session(sessions, "OKX", 1, now)
            scope = AccountScope("owner", "okx", "uid:" + "b" * 64)
            ledger = ExecutionLedger(journal.connect)
            ops = PositionOperations(ledger, sessions, "owner", {}, {}, lambda *_: True)
            rules = InstrumentRules("okx", "BTC/USDT", "BTC-USDT", "BTC", "USDT", Decimal("0.01"),
                                    Decimal("0.01"), Decimal("0.01"), None)
            book = OrderBook("BTC/USDT", "okx", ((Decimal("99.99"), Decimal(3)),), ((Decimal(100), Decimal(3)),),
                             now, None)
            plan = {"entry_min": 99, "entry_max": 100, "stop": 99.5, "tp1": 102, "tp2": 105,
                    "fee_rate": 0.001, "extra_cost_per_side": 0.001}
            rates = {"USDT": Decimal(1)}
            first = {"id": "first", "expires_at": now + 30}
            held = {**first, "id": "held"}

            # The user bought more manually than the displayed first sizing.
            _, original_version, _ = ops._reserve(first, active, scope, rules, book, plan, Decimal(100), rates, now)
            ops.risk.mark_shown("owner", "first", original_version, now)
            fill = Fill("1", "11", "buy", Decimal("0.7"), Decimal(100), Decimal(0), "", now)
            ledger.bind("owner", "first", active.id, "okx", "BTC/USDT", scope.account, "buy", [fill], start=now - 5,
                        order_state=OrderState("11", "buy", Decimal(0), True, now, fill.quantity))
            with closing(ledger.connect()) as db, db:
                db.execute("INSERT INTO execution_sync VALUES(?,?,?,?,?,?,?)",
                           ("owner", "okx", scope.account, now, now, 1, 1))

            reserved, version, _ = ops._reserve(held, active, scope, rules, book, plan, Decimal(100), rates, now)
            ops.risk.mark_shown("owner", "held", version, now)
            partial = Fill("2", "12", "buy", Decimal("0.05"), Decimal(100), Decimal(0), "", now)
            remaining = reserved.quantity - partial.quantity
            ledger.bind("owner", "held", active.id, "okx", "BTC/USDT", scope.account, "buy", [partial], start=now - 5,
                        order_state=OrderState("12", "buy", remaining, False, now, partial.quantity,
                                               now - 1, limit_price=reserved.price))
            with closing(ledger.connect()) as db, db:
                db.execute("""
                    INSERT INTO signal_size_reservations
                    (route,signal,session,quote,value_usdt,risk_usdt,native_value,expires_at,venue,account)
                    VALUES('owner','prior-reserve',?,'USDT','2','0.01','2',?,'okx',?)
                """, (active.id, now + 30, scope.account))
            sessions.handle("owner", 6, "/stop", as_of=now)
            replacement = start_session(sessions, "OKX", 7, now + 1, budget=500)
            with patch("live_position_ops.time.time", return_value=now + 1):
                third, _, total = ops._reserve({**first, "id": "third"}, replacement, scope, rules, book, plan,
                                                Decimal(500), rates, now + 1)
            btc_committed = Decimal(75) + remaining * reserved.price * (1 + reserved.fee_rate)
            self.assertEqual(total.committed_usdt, btc_committed + 2)
            self.assertEqual(total.committed_by_base, (("BTC", btc_committed),))
            self.assertEqual(third.quantity, Decimal("0.08"))
            self.assertLessEqual(total.committed_usdt + third.notional_with_cost, Decimal(100))

    async def test_partial_remainder_survives_expiry_and_sizing_waits_for_fresh_sync(self):
        now = time.time()
        with TemporaryDirectory() as folder:
            live = LiveJournal(Path(folder) / "live.sqlite3")
            sessions = SessionJournal(live.connect)
            active = start_session(sessions, "OKX", 1, now, budget=350)
            scope = AccountScope("owner", "okx", "uid:" + "c" * 64)
            market = Market(None, "okx")
            ledger = ExecutionLedger(live.connect)
            ops = PositionOperations(ledger, sessions, "owner", {"okx": market}, {}, lambda *_: True)
            rules = InstrumentRules("okx", "BTC/USDT", "BTC-USDT", "BTC", "USDT", Decimal("0.5"),
                                    Decimal("0.1"), Decimal("0.1"), None)
            book = OrderBook("BTC/USDT", "okx", ((Decimal("99.75"), Decimal(1)),), ((Decimal(100), Decimal(3)),),
                             now, None)
            plan = {"entry_min": 99, "entry_max": 100, "stop": 92, "tp1": 113, "tp2": 125,
                    "fee_rate": 0.001, "extra_cost_per_side": 0.001}
            first = {"id": "first", "expires_at": now + 30, "plan": plan}
            second = {**first, "id": "second"}
            args = (active, scope, rules, book, plan, Decimal(70), {"USDT": Decimal(1)}, now)
            model, version, _ = ops._reserve(first, *args)
            ops.risk.mark_shown("owner", "first", version, now)
            fill = Fill("1", "11", "buy", Decimal("0.2"), Decimal(100), Decimal(0), "", now)
            ledger.bind("owner", "first", active.id, "okx", "BTC/USDT", scope.account, "buy", [fill],
                        start=now - 5, order_state=OrderState(
                            "11", "buy", model.quantity - fill.quantity, False, now, fill.quantity,
                            now - 1, limit_price=model.price,
                        ))
            with closing(ledger.connect()) as db, db:
                db.execute("UPDATE signal_size_reservations SET expires_at=?", (now - 1,))
            with self.assertRaisesRegex(PositionError, "Сверка открытых позиций неполна"):
                ops._reserve(second, *args)
            with closing(ledger.connect()) as db, db:
                db.execute("INSERT INTO execution_sync VALUES(?,?,?,?,?,?,?)",
                           ("owner", "okx", scope.account, now, now, 2, 2))
            future = now + 3600
            for sync_stamp, order_stamp, reason in (
                (future, now, "Сверка открытых позиций неполна"),
                (now, future, "Сверка ордеров устарела или неполна"),
                (now, float("inf"), "Сверка ордеров устарела или неполна"),
            ):
                with self.subTest(sync_stamp=sync_stamp, order_stamp=order_stamp):
                    with closing(ledger.connect()) as db, db:
                        db.execute("UPDATE execution_sync SET last_success=?", (sync_stamp,))
                        db.execute("UPDATE signal_order_links SET order_observed_at=?", (order_stamp,))
                    with self.assertRaisesRegex(PositionError, reason):
                        ops._reserve(second, *args)
            with closing(ledger.connect()) as db, db:
                db.execute("UPDATE signal_order_links SET order_observed_at=?", (now,))
            with self.assertRaises(MarketError):
                ops._reserve(second, *args)
            link, = ledger.linked_orders("owner", "first")
            ledger.refresh(link, [], OrderState("11", "buy", Decimal(0), True, now, Decimal("0.2")))
            smaller, _, _ = ops._reserve(second, *args)
            self.assertGreaterEqual(smaller.quantity, Decimal("0.2"))

    async def test_unlinked_sale_is_remembered_and_requires_owner_choice(self):
        now = time.time() - 2
        with TemporaryDirectory() as folder:
            live = LiveJournal(Path(folder) / "live.sqlite3")
            sessions = SessionJournal(live.connect)
            active = start_session(sessions, "Binance", 1, now)
            event = live.observe(release(now))
            assert event is not None
            card = live.issue_setup(event, "binance", "BTC/USDT", technical_plan(now), as_of=now,
                                    telegram_route="owner", session=active)
            assert card is not None
            live.telegram.claim_send("owner", now)
            live.telegram.finish_send(card["id"], DeliveryResult("sent", message_id=9), now)
            ledger = ExecutionLedger(live.connect)
            position = ledger.bind(
                "owner", card["id"], active.id, "binance", "BTC/USDT", "uid:" + "d" * 64, "buy",
                [Fill("1", "10", "buy", Decimal(1), Decimal(100), Decimal(0), "", now + 1)],
                start=now,
            )
            reader = Mock(spec=BinanceVenueReader)
            reader.read = AsyncMock(return_value=[
                Fill("2", "11", "sell", Decimal(1), Decimal(101), Decimal(0), "", now + 1.5),
            ])
            ops = PositionOperations(ledger, sessions, "owner", {}, {"binance": reader}, live.setup_current)
            self.assertTrue(await ops._find_sales(reader, [position]))
            self.assertTrue(await ops._find_sales(reader, [position]))
            self.assertEqual(ops.notices.health("owner"), {"pending": 1})
            notice = ops.notices.claim("owner", as_of=time.time())
            assert notice is not None
            self.assertEqual(len(notice.payload["choices"]), 2)
            self.assertEqual(ledger.orders("owner", card["id"]), [("10", "buy")])
            reply = await ops.callback(notice.payload["choices"][1][1], 9)
            assert reply is not None
            self.assertIn("относится к другой сделке", reply.text)

    async def test_day_and_week_use_selected_venue_or_most_recent_session(self):
        now = 1_800_000_000
        with TemporaryDirectory() as folder:
            live = LiveJournal(Path(folder) / "live.sqlite3")
            sessions = SessionJournal(live.connect)
            start_session(sessions, "Binance", 1, now)
            markets = {venue: Market(None, venue) for venue in ("okx", "binance")}
            ops = PositionOperations(ExecutionLedger(live.connect), sessions, "owner", markets, {}, live.setup_current)
            with patch("live_position_ops.time.time", return_value=now + 1):
                for command in ("/day", "/week"):
                    default = await ops.command(command)
                    selected = await ops.command(f"{command} OKX")
                    invalid = await ops.command(f"{command} unlisted")
                    extra = await ops.command(f"{command} OKX Binance")
                    assert default is not None and selected is not None and invalid is not None and extra is not None
                    self.assertIn("BINANCE", default.text)
                    self.assertIn("100 USDT", default.text)
                    if command == "/week":
                        self.assertIn("+5%", default.text)
                        self.assertIn("5 USDT", default.text)
                    else:
                        self.assertNotIn("цель", default.text.casefold())
                        self.assertNotIn("порог", default.text.casefold())
                    self.assertIn("OKX", selected.text)
                    self.assertNotIn("100 USDT", selected.text)
                    self.assertIn("Укажи площадку", invalid.text)
                    self.assertIn(f"Формат {command}", extra.text)

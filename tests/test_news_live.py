import asyncio
import json
import time
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pandas as pd

from live_delivery import TelegramPublisher
from live_execution_ledger import ExecutionLedger
from live_expectancy import ExecutionExpectancy
from live_position_ops import PositionOperations
from live_session import SessionJournal, moscow_week_start
from live_session_pnl import FillHistoryUnavailable
from live_telegram import MARKET_CHART_SOURCE, DeliveryResult, _render
from market import InstrumentRules, Market, MarketError, Quote
from news_agent_team import ROLE_GROUPS
from news_live import (
    LiveJournal,
    LiveMonitor,
    ScanMarket,
    classify_live_event,
    review_verdict,
    run_monitor,
)
from official_news import NewsItem
from strategies import BASELINE


def release(now, revision="r1", source="fed"):
    return NewsItem(
        id="latest-release", source=source, publisher="Federal Reserve", title="Federal Reserve issues FOMC statement",
        url="https://www.federalreserve.gov/newsevents/pressreleases/example.htm",
        published_at=now - 3600, fetched_at=now - 1800, revision=revision,
    )


def technical_plan(now):
    return {"price": 100.0, "stop": 98.0, "tp1": 103.0, "tp2": 105.0, "entry_min": 99.0,
            "entry_max": 100.0, "stressed_ratio": 1.5, "fee_rate": 0.001,
            "extra_cost_per_side": 0.001, "quote_asset": "USDT", "quote_observed_at": now,
            "valid_until": now + 180}


class LiveSignalTests(unittest.TestCase):
    def test_technical_setup_is_durable_and_does_not_occupy_a_trade(self):
        now = time.time()
        with TemporaryDirectory() as root:
            path = Path(root) / "live.sqlite3"
            journal = LiveJournal(path)
            event = journal.observe(release(now))
            self.assertIsNone(journal.issue_setup(event, "okx", "BTC/USDT", technical_plan(now - 6),
                                                  as_of=now, telegram_route="owner"))
            setup = journal.issue_setup(event, "okx", "BTC/USDT", technical_plan(now),
                                        as_of=now, telegram_route="owner")
            self.assertIsNotNone(setup)
            assert setup is not None
            self.assertEqual(setup["type"], "technical_setup")
            self.assertNotIn("qty", setup["plan"])
            journal = LiveJournal(path)
            self.assertIsNone(journal.issue_setup(event, "okx", "BTC/USDT", technical_plan(now),
                                                  as_of=now, telegram_route="owner"))
            self.assertEqual(journal.telegram.claim_send("owner", now), setup)
            trade = journal.issue(event, "okx", "BTC/USDT", {"loss": 1.0}, cap=2.0, as_of=now)
            self.assertIsNotNone(trade)
            self.assertEqual(journal.report()["technical_setups"], {"active": 1})
            changes = journal.invalidate({"fed": "ok"}, now + 1, listed=set())
            self.assertEqual({row["type"] for row in changes}, {"signal_update", "technical_setup_update"})

    def test_technical_card_limit_is_rolling_per_chat_and_survives_restart(self):
        now = time.time()
        with TemporaryDirectory() as root:
            path = Path(root) / "live.sqlite3"
            journal = LiveJournal(path)
            event = journal.observe(release(now))
            for index in range(30):
                stamp = now + index
                self.assertIsNotNone(journal.issue_setup(event, "okx", f"ASSET{index}/USDT",
                                                         technical_plan(stamp), as_of=stamp, telegram_route="owner"))
            # Delivered cards consume the rolling quota even after the alert expires.
            with closing(journal.connect()) as db, db:
                db.execute("UPDATE telegram_deliveries SET state='sent'")
            journal = LiveJournal(path)
            self.assertIsNone(journal.issue_setup(event, "binance", "NEW/USDT", technical_plan(now + 299),
                                                  as_of=now + 299, telegram_route="owner"))
            self.assertIsNotNone(journal.issue_setup(event, "binance", "OTHER/USDT", technical_plan(now + 299),
                                                     as_of=now + 299, telegram_route="other-chat"))
            self.assertIsNotNone(journal.issue_setup(event, "binance", "NEW/USDT", technical_plan(now + 300),
                                                     as_of=now + 300, telegram_route="owner"))
            self.assertIsNone(journal.issue_setup(event, "okx", "LAST/USDT", technical_plan(now + 300),
                                                  as_of=now + 300, telegram_route="owner"))

    def test_gate_distinguishes_direct_events_from_cross_market_research(self):
        self.assertEqual(classify_live_event("fed", "Federal Reserve issues FOMC statement"),
                         ("us_monetary_policy", True))
        self.assertEqual(classify_live_event("nvidia", "NVIDIA board reinstates Jensen Huang as CEO"),
                         ("nvidia_leadership", False))

    def test_global_market_topics_are_recognized_across_publishers(self):
        for source, title, family in (
            ("unpress", "Security Council announces ceasefire agreement", "geopolitics"),
            ("eia", "Inventory of crude oil rises", "energy_supply"),
            ("trade", "Commission publishes tariff changes", "international_trade"),
            ("treasury", "Treasury announces new sanctions", "sanctions"),
            ("issuer", "Quarterly earnings released after merger", "corporate_events"),
            ("exchange", "Clearing outage resolved", "market_infrastructure"),
        ):
            with self.subTest(source=source):
                self.assertEqual(classify_live_event(source, title), (family, False))
        self.assertEqual(classify_live_event("boe", "Bank Rate maintained at 3.75%"), ("uk_monetary_policy", True))
        self.assertEqual(classify_live_event("bea", "Gross Domestic Product, Third Quarter"), ("us_gdp_release", False))
        self.assertEqual(classify_live_event("unpress", "Council adopts meeting agenda"), ("uncatalogued", False))

    def test_durable_once_per_event_and_risk_restricted(self):
        now = time.time()
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            event = db.observe(release(now))
            self.assertIsNotNone(event)
            first = db.issue(event, "okx", "BTC/USDT", {"loss": 7.0}, cap=10, as_of=now)
            assert first is not None
            self.assertEqual(first["status"], "active")
            self.assertIsNone(db.issue(event, "okx", "ETH/USDT", {"loss": 4.0}, cap=10, as_of=now))
            db = LiveJournal(Path(root) / "live.sqlite3")
            self.assertIsNone(db.issue(event, "okx", "BTC/USDT", {"loss": 5.0}, cap=10, as_of=now + 40))

    def test_correction_invalidates_one_alert_and_keeps_history(self):
        now = time.time()
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            event = db.observe(release(now))
            self.assertIsNotNone(event)
            db.issue(event, "okx", "BTC/USDT", {"loss": 2.0}, cap=3, as_of=now)
            revised = release(now + 1801, "r2")
            db.observe(revised)
            expired = db.invalidate({"fed": "ok"}, now + 2)
            self.assertEqual([row["reason"] for row in expired], ["source_revision_changed"])
            self.assertEqual(db.report()["signals"]["cancelled"], 1)
            self.assertEqual(db.invalidate({"fed": "ok"}, now + 3), [])

    def test_stale_quote_or_plan_cannot_create_an_alert(self):
        now = time.time()
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            event = db.observe(release(now))
            for plan in ({"loss": 1, "quote_observed_at": now - 6}, {"loss": 1, "valid_until": now - 1}):
                self.assertIsNone(db.issue(event, "okx", "BTC/USDT", plan, cap=10, as_of=now))

    def test_risk_remains_reserved_after_telegram_card_expires(self):
        now = time.time()
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            event = db.observe(release(now))
            self.assertIsNotNone(db.issue(event, "okx", "BTC/USDT", {"loss": 7.0}, cap=10, as_of=now))
            self.assertIsNone(db.issue(event, "okx", "ETH/USDT", {"loss": 4.0}, cap=10, as_of=now + 10))
            self.assertIsNotNone(db.issue(event, "okx", "ETH/USDT", {"loss": 4.0}, cap=10, as_of=now + 301))

    def test_daily_risk_charges_confirmed_entry_day_and_survives_closure(self):
        midnight = datetime(2026, 11, 25, 21, tzinfo=UTC).timestamp()
        options = {"cap": 1.0, "daily_risk_cap": 0.25, "budget": 100,
                   "telegram_route": "owner", "reply_required": True}
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            event = db.observe(release(midnight - 2))
            plan = {"loss": 0.20, "qty": 0.1, "price": 30}
            card = db.issue(event, "okx", "BTC/USDT", plan, as_of=midnight - 2, **options)
            self.assertIsNotNone(card)
            self.assertIsNotNone(db.telegram.claim_send("owner", midnight - 2))
            assert card is not None
            db.telegram.finish_send(card["id"], DeliveryResult("sent", message_id=50), midnight - 2)

            db = LiveJournal(Path(root) / "live.sqlite3")
            with patch("live_slots.time.time", return_value=midnight):
                self.assertEqual(db.slots.respond(card["id"], "enter", route="owner", message_id=50), "entered")
            with patch("live_slots.time.time", return_value=midnight + 86_400):
                self.assertEqual(db.slots.respond(card["id"], "enter", route="owner", message_id=50), "unchanged")
            with patch("live_slots.time.time", return_value=midnight + 1):
                self.assertEqual(db.slots.respond(card["id"], "close", route="owner", message_id=50), "closed")

            candidate = {**plan, "loss": 0.10}
            self.assertIsNone(db.issue(event, "okx", "ETH/USDT", candidate, as_of=midnight + 1, **options))
            reason = db.check_capacity("ETH/USDT", candidate, cap=1.0, budget=100, as_of=midnight + 1,
                                       portfolio=None, daily_risk_cap=0.25, telegram_route="owner")
            self.assertEqual(reason, "daily_planned_risk_limit")
            second_day = midnight + 86_400
            later = db.observe(replace(release(second_day), id="later-event"))
            self.assertIsNotNone(db.issue(later, "okx", "ETH/USDT", candidate, as_of=second_day, **options))

    def test_daily_risk_keeps_carried_position_booked_after_closing_today(self):
        midnight = datetime(2026, 11, 25, 21, tzinfo=UTC).timestamp()
        options = {"cap": 1.0, "daily_risk_cap": 0.25, "budget": 100,
                   "telegram_route": "owner", "reply_required": True}
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            event = db.observe(release(midnight - 3))
            plan = {"loss": 0.20, "qty": 0.1, "price": 30}
            card = db.issue(event, "okx", "BTC/USDT", plan, as_of=midnight - 3, **options)
            db.telegram.claim_send("owner", midnight - 3)
            assert card is not None
            db.telegram.finish_send(card["id"], DeliveryResult("sent", message_id=50), midnight - 3)
            with patch("live_slots.time.time", return_value=midnight - 2):
                self.assertEqual(db.slots.respond(card["id"], "enter", route="owner", message_id=50), "entered")
            with patch("live_slots.time.time", return_value=midnight + 5):
                self.assertEqual(db.slots.respond(card["id"], "close", route="owner", message_id=50), "closed")
            self.assertIsNone(db.issue(event, "okx", "ETH/USDT", plan, as_of=midnight + 6, **options))

    def test_daily_risk_releases_a_skipped_card_without_charging_it(self):
        now = time.time()
        options = {"cap": 1.0, "daily_risk_cap": 0.25, "budget": 100,
                   "telegram_route": "owner", "reply_required": True}
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            event = db.observe(release(now))
            plan = {"loss": 0.20, "qty": 0.1, "price": 30}
            card = db.issue(event, "okx", "BTC/USDT", plan, as_of=now, **options)
            self.assertIsNotNone(card)
            db.telegram.claim_send("owner", now)
            assert card is not None
            db.telegram.finish_send(card["id"], DeliveryResult("sent", message_id=50), now)
            self.assertEqual(db.slots.respond(card["id"], "skip", route="owner", message_id=50), "skipped")
            self.assertIsNotNone(db.issue(event, "okx", "ETH/USDT", plan, as_of=now + 1, **options))

    def test_open_positions_and_unallocated_cash_apply_before_issuance(self):
        now = time.time()
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            event = db.observe(release(now))
            portfolio = SimpleNamespace(observed_at=now - 10, open_symbols={"BTC/USDT"},
                                        stressed_risk_usdt=6.0, available_cash_usdt=40.0)
            plan = {"loss": 1.0, "qty": 0.5, "price": 100.0}
            for symbol, candidate in (
                ("BTC/USDT", plan),
                ("ETH/USDT", plan),
                ("ETH/USDT", {**plan, "qty": 0.25, "loss": 5.0}),
            ):
                self.assertIsNone(db.issue(event, "okx", symbol, candidate, cap=10, as_of=now, portfolio=portfolio))
            self.assertIsNotNone(db.issue(event, "okx", "ETH/USDT", {**plan, "qty": 0.25},
                                          cap=10, as_of=now, portfolio=portfolio))

    def test_uses_open_portfolio_as_of_latest_snapshot_without_double_counting_older_alerts(self):
        now = time.time()
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            event = db.observe(release(now))
            plan = {"loss": 5.0, "qty": 1.0, "price": 45.0}
            self.assertIsNotNone(db.issue(event, "okx", "BTC/USDT", plan, cap=10, budget=80, as_of=now))
            self.assertIsNone(db.issue(event, "okx", "ETH/USDT", plan, cap=10, budget=80, as_of=now + 1))
            portfolio = SimpleNamespace(observed_at=now + 2, open_symbols=set(),
                                        stressed_risk_usdt=0.0, available_cash_usdt=80.0)
            self.assertIsNotNone(db.issue(event, "okx", "ETH/USDT", plan,
                                          cap=10, budget=80, as_of=now + 3, portfolio=portfolio))


def team_results():
    return [{"agent": name, "group": group, "decision": "support", "reason": "fixture", "pnl": "fixture"}
            for group, roles in ROLE_GROUPS for name, _ in roles]


def reaction(direction="up"):
    return {"direction": direction, "reaction_pct": 2.5 if direction == "up" else -3.0,
            "btc_reaction_pct": -1.0, "latest_closed_at": 1_000_000,
            "baseline_closed_at": 999_000, "first_post_event_open": "1970-01-12T13:38:20+00:00"}


class LiveFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_scanner_reloads_the_saved_custom_venue_without_falling_back(self):
        now = time.time()
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            sessions.enable_venue("kraken")
            for index, value in enumerate(("/start", "Kraken, 75 USDT, 1ч", "Нет активов", "Начать"), 1):
                sessions.handle("owner", index, value, as_of=now)

            saved_sessions = SessionJournal(journal.connect)
            saved = saved_sessions.active("owner", as_of=now)
            assert saved is not None
            self.assertEqual(saved.venue, "kraken")
            markets = {"okx": Market(None, "okx")}
            custom_market = Mock(spec=Market, exchange="kraken")

            async def load(venue):
                markets[venue] = custom_market
                return venue

            load_venue = AsyncMock(side_effect=[MarketError("temporary failure"), None])
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], history_file=None, budget=None, team=False)
            publisher = SimpleNamespace(route="owner", flush=AsyncMock())
            monitor = LiveMonitor(
                None, None, journal, options, publisher=publisher, sessions=saved_sessions, markets=markets,
                load_venue=load_venue,
            )
            with (
                patch.object(monitor, "refresh_sources", new=AsyncMock(return_value=([], {}, set()))),
                patch("news_live.fetch_discovery_news", new=AsyncMock(return_value=([], {}))),
                patch.object(monitor, "scan_symbols", new=AsyncMock(return_value=("BTC/EUR",))) as scan,
                patch("news_live.emit"),
            ):
                await monitor.scan_once()
                scan.assert_not_awaited()
                load_venue.side_effect = load
                await monitor.scan_once()
                scan.assert_awaited_once()
            self.assertEqual([attempt.args[0] for attempt in load_venue.await_args_list], ["kraken"] * 2)
            self.assertEqual(monitor.venue, "kraken")
            self.assertIs(monitor.market, custom_market)
            self.assertIs(monitor.scan_market.market, custom_market)

    async def test_active_session_can_deliver_chart_without_news_and_expires_normally(self):
        now = 1_800_000_015.0
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            publisher = TelegramPublisher(Mock(), 42, "owner", journal.telegram, session_only=True)
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], budget=None, team=False, history_file=None)
            monitor = LiveMonitor(
                None, None, journal, options, publisher, technical_fee_rate=0.001, sessions=sessions,
                collect_market_evidence=True,
            )
            draft = {"setup": {"score": 85, "snapshot_5m_close": now - 15}, "market": {}}
            with (
                patch("news_live.time.time", return_value=now),
                patch("news_live.fetch_official_news", new=AsyncMock(return_value=([], {"fed": "down"}))),
                patch("news_live.fetch_discovery_news", new=AsyncMock(return_value=([], {}))),
                patch("news_live.prepare_chart_candidate", new=AsyncMock(return_value=(draft, ""))) as chart,
                patch.object(monitor, "technical_history", return_value={
                    ("BTC/USDT", MARKET_CHART_SOURCE, BASELINE): ExecutionExpectancy(50, 50, 26, 0.8, 0.2, "supported"),
                }),
                patch("news_live.load_fresh_quotes", new=AsyncMock(return_value={
                    "BTC/USDT": Quote("BTC/USDT", "okx", 99.99, 100, 10, 10, now),
                })),
                patch.object(monitor.market, "instrument_rules", new=AsyncMock(return_value=InstrumentRules(
                    venue="okx", symbol="BTC/USDT", native_id="BTC-USDT", base="BTC", quote="USDT",
                    quantity_step=Decimal("0.001"), tick_size=Decimal("0.01"),
                    min_quantity=Decimal("0.001"), max_quantity=None, min_notional=Decimal(1),
                ))),
                patch("news_live.refresh_technical_setup", new=AsyncMock(return_value=(technical_plan(now), ""))),
                patch("live_delivery.send_signal", new=AsyncMock(
                    return_value=DeliveryResult("sent", message_id=42),
                )) as send,
                patch("news_live.emit"),
            ):
                await monitor.scan_once()
                chart.assert_not_awaited()
                for index, value in enumerate(("/start", "OKX, 100 USDT, 1ч", "Нет активов", "Начать"), 1):
                    sessions.handle("owner", index, value, as_of=now)
                await monitor.scan_once()
                await monitor.scan_once()
                send.assert_awaited_once()
                assert send.await_args is not None
                payload = send.await_args.args[2]
                self.assertEqual(payload["source"], MARKET_CHART_SOURCE)
                self.assertIsNone(payload["url"])
                caption = _render(payload)[0]
                self.assertIn("По графику", caption)
                self.assertIn("положительная оценка", caption)
                self.assertEqual(journal.market_evidence.entry_observation_counts(), [
                    {"venue": "okx", "source": MARKET_CHART_SOURCE, "decision": "eligible", "n": 1},
                ])
                self.assertFalse(journal.current_news(now))
                self.assertTrue(journal.setup_current(payload, now + 1))
                self.assertFalse(journal.invalidate({"fed": "down"}, now + 1, set()))
                changes = journal.invalidate({"fed": "down"}, payload["expires_at"], set())
                self.assertEqual([x["reason"] for x in changes], ["alert_expired"])
                self.assertFalse(journal.setup_current(payload, payload["expires_at"]))

    async def test_technical_signal_reaches_telegram_without_portfolio_history_or_agent(self):
        now = time.time()
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], budget=None,
                                      team=False, history_file=None)
            publisher = TelegramPublisher(object(), 1234, "owner", journal.telegram)
            monitor = LiveMonitor(None, None, journal, options, publisher=publisher, technical_fee_rate=0.001)
            with (
                patch("news_live.fetch_official_news", new=AsyncMock(return_value=([release(now)], {"fed": "ok"}))),
                patch("news_live.fetch_discovery_news", new=AsyncMock(return_value=([], {}))),
                patch("news_live.analyze_reaction", new=AsyncMock(
                    return_value=(reaction(), "", {"setup": {"score": 85}, "market": reaction()}, ""),
                )),
                patch("news_live.load_fresh_quotes", new=AsyncMock(return_value={
                    "BTC/USDT": Quote("BTC/USDT", "okx", 99.99, 100, 10, 10, now),
                }), create=True),
                patch("news_live.refresh_technical_setup",
                      new=AsyncMock(return_value=(technical_plan(now), "")), create=True) as levels,
                patch("news_live.analyze_team", new=AsyncMock()) as team,
                patch("live_delivery.send_signal",
                      new=AsyncMock(return_value=DeliveryResult("sent", message_id=42))) as send,
                patch("live_delivery.emit"),
                patch("news_live.emit"),
            ):
                await monitor.scan_once()
                await monitor.scan_once()
            send.assert_awaited_once()
            assert send.await_args is not None
            self.assertEqual(send.await_args.args[2]["type"], "technical_setup")
            levels.assert_awaited_once()
            team.assert_not_awaited()
            report = journal.report()
            self.assertEqual(report["signals"], {})
            self.assertEqual(report["technical_setups"], {"active": 1})
            self.assertEqual(report["telegram_deliveries"], {"sent": 1})

    async def test_technical_cards_rank_beyond_the_first_sixteen_using_one_batch(self):
        now = time.time()
        symbols = [f"ASSET{i:02}/USDT" for i in range(18)]
        books = {symbol: Quote(symbol, "okx", 99.99, 100, 10, 10, now) for symbol in symbols}
        options = SimpleNamespace(venue="okx", symbols=symbols)
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            event = journal.observe(release(now))
            assert event is not None
            publisher = SimpleNamespace(route="owner", flush=AsyncMock())
            monitor = LiveMonitor(None, None, journal, options, publisher=publisher, technical_fee_rate=0.001)
            monitor.listed_news = {(event["id"], event["revision"])}
            candidates = [
                (event, symbol, {"setup": {"symbol": symbol, "score": 100 - i}, "market": {}})
                for i, symbol in enumerate(symbols)
            ]

            async def price(_market, setup, _fee, *, quote=None):
                symbol = setup["symbol"]
                self.assertIs(quote, books[symbol])
                return {**technical_plan(now), "stressed_ratio": 1 + symbols.index(symbol) / 10}, ""

            with (
                patch("news_live.load_fresh_quotes", new=AsyncMock(return_value=books), create=True) as batch,
                patch("news_live.refresh_technical_setup", new=AsyncMock(side_effect=price)),
                patch("news_live.emit") as output,
            ):
                await monitor.publish_technical_setups(candidates)
            batch.assert_awaited_once()
            assert batch.await_args is not None
            self.assertEqual(tuple(batch.await_args.args[1]), tuple(symbols))
            self.assertEqual([call.args[0]["symbol"] for call in output.call_args_list], symbols[-10:][::-1])
            self.assertEqual(journal.report()["technical_setups"], {"active": 10})
            publisher.flush.assert_awaited_once()

    def test_return_to_five_only_refreshes_unsent_goals_after_fresh_verification(self):
        now = 1_800_000_000
        week = int(moscow_week_start(now))
        for previous, state, other_sent in (
            (5, "sent", False), (10, "sent", False), (5, "unconfirmed", False),
            (10, "sending", False), (10, "pending", True), (5, "pending", False),
            (10, "prepared", False), (10, "superseded", False), (10, None, False),
        ):
            with self.subTest(level=previous, state=state, other_sent=other_sent), TemporaryDirectory() as root:
                journal = LiveJournal(Path(root) / "live.sqlite3")
                sessions = SessionJournal(journal.connect)
                for i, command in enumerate(("/start", "OKX, 100 USDT, 1ч", "Нет активов", "Начать"), 1):
                    sessions.handle("owner", i, command, as_of=now)
                active = sessions.active("owner", as_of=now)
                assert active is not None
                markets = {"okx": Market(None, "okx")}
                positions = PositionOperations(ExecutionLedger(journal.connect), sessions, "owner", markets,
                                               {"okx": Mock()}, journal.setup_current)
                publisher = TelegramPublisher(Mock(), 42, "owner", journal.telegram, session_only=True)
                monitor = LiveMonitor(None, None, journal, SimpleNamespace(venue="okx", symbols=[], history_file=None,
                                      team=False, budget=None), publisher=publisher, technical_fee_rate=0.001,
                                      sessions=sessions, markets=markets, position_ops=positions)
                prefix = f"weekly-target:okx:{week}:"
                old_id, new_id = prefix + str(previous), prefix + "5:v2"
                with closing(journal.connect()) as db, db:
                    db.execute("INSERT INTO live_weekly_targets VALUES(?,?,?,?,?)",
                               ("owner", "okx", week, previous, now - 60))
                    if state:
                        positions.notices.enqueue("owner", old_id, {"text": "old"}, as_of=now, db=db)
                        db.execute("UPDATE trade_notices SET state=? WHERE identity=?", (state, old_id))
                    if other_sent:
                        positions.notices.enqueue("owner", prefix+"5", {"text": "sent"}, as_of=now, db=db)
                        db.execute("UPDATE trade_notices SET state='sent' WHERE identity=?", (prefix+"5",))
                with patch("news_live.verified_weekly_profit") as profit:
                    for value in (None, (Decimal(100), Decimal("4.999"))):
                        profit.return_value = value
                        monitor.update_weekly_target(active, as_of=now)
                        with closing(journal.connect()) as db:
                            self.assertIsNone(db.execute("SELECT 1 FROM trade_notices WHERE identity=?",
                                                         (new_id,)).fetchone())
                    profit.return_value = (Decimal(100), Decimal(5))
                    for stamp in (now, now+1):
                        monitor.update_weekly_target(active, as_of=stamp)
                refresh = not other_sent and state in ("pending", "prepared", "superseded")
                with closing(journal.connect()) as db:
                    self.assertEqual(tuple(db.execute("SELECT percent,reached_at FROM live_weekly_targets").fetchone()),
                                     (previous, now-60))
                    rows = dict(db.execute("SELECT identity,state FROM trade_notices"))
                    self.assertEqual(rows.get(new_id), "pending" if refresh else None)
                    self.assertEqual(rows.get(old_id), "superseded" if refresh else state)

    async def test_verified_weekly_goal_prompts_once_without_interrupting_entries(self):
        now = datetime(2026, 12, 5, 20, 58, tzinfo=UTC).timestamp()
        week = moscow_week_start(now)
        options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], history_file=None, team=False, budget=None)
        with TemporaryDirectory() as root:
            path = Path(root) / "live.sqlite3"

            def runtime():
                journal = LiveJournal(path)
                sessions = SessionJournal(journal.connect)
                markets = {"okx": Market(None, "okx")}
                positions = PositionOperations(ExecutionLedger(journal.connect), sessions, "owner", markets,
                                               {"okx": Mock()}, journal.setup_current)
                publisher = TelegramPublisher(Mock(), 42, "owner", journal.telegram, session_only=True)
                monitor = LiveMonitor(None, None, journal, options, publisher=publisher, technical_fee_rate=0.001,
                                      sessions=sessions, markets=markets, position_ops=positions)
                return journal, sessions, positions.notices, monitor

            def start_session(sessions, stamp, next_update):
                messages = ("/start", "OKX, 100 USDT, 1ч", "Нет активов", "Начать")
                for update_id, command in enumerate(messages, next_update):
                    sessions.handle("owner", update_id, command, as_of=stamp)
                session = sessions.active("owner", as_of=stamp)
                assert session is not None
                return session

            journal, sessions, notices, monitor = runtime()
            active = start_session(sessions, now, 1)
            event = journal.observe(release(now))
            assert event is not None

            def issue(journal, symbol, session, stamp=now):
                return journal.issue_setup(event, "okx", symbol, technical_plan(stamp), as_of=stamp,
                                           telegram_route="owner", session=session)

            def source_fixture(current_monitor):
                return patch.object(
                    current_monitor, "refresh_sources", new=AsyncMock(return_value=(
                        [release(now)], {"fed": "ok"}, {(event["id"], event["revision"])},
                    )),
                )

            with (
                patch("news_live.time.time", return_value=now),
                patch("news_live.verified_weekly_profit", return_value=None) as profit,
                patch("news_live.fetch_discovery_news", new=AsyncMock(return_value=([], {}))),
                patch("news_live.emit"),
                source_fixture(monitor),
                patch.object(monitor, "scan_symbols", new=AsyncMock(return_value=())) as scan,
            ):
                await monitor.scan_once()
                self.assertEqual(notices.health("owner"), {})
                scan.assert_awaited_once()

                profit.return_value = (Decimal(100), Decimal("4.999"))
                await monitor.scan_once()
                await monitor.scan_once()
                self.assertEqual(notices.health("owner"), {})
                self.assertEqual(scan.await_count, 3)

                sent = issue(journal, "BTC/USDT", active)
                assert sent is not None
                self.assertEqual(journal.telegram.claim_send("owner", now, session_only=True), sent)
                journal.telegram.finish_send(sent["id"], DeliveryResult("sent", message_id=10), now)

                sending = issue(journal, "ETH/USDT", active)
                assert sending is not None
                self.assertEqual(journal.telegram.claim_send("owner", now, session_only=True), sending)
                pending = issue(journal, "SOL/USDT", active)
                self.assertIsNotNone(pending)

                profit.return_value = (Decimal(100), Decimal("5.000"))
                with (
                    patch.object(notices, "enqueue", side_effect=RuntimeError("storage failure")),
                    self.assertRaisesRegex(RuntimeError, "storage failure"),
                ):
                    monitor.update_weekly_target(active, as_of=now)
                with patch.object(notices, "enqueue", return_value=False):
                    monitor.update_weekly_target(active, as_of=now)
                with closing(journal.connect()) as db:
                    self.assertIsNone(db.execute(
                        "SELECT percent,reached_at FROM live_weekly_targets WHERE route='owner' AND venue='okx'",
                    ).fetchone())
                self.assertEqual(notices.health("owner"), {})
                await monitor.scan_once()
                self.assertEqual(notices.health("owner"), {"pending": 1})
                self.assertEqual(scan.await_count, 4)

                profit.return_value = (Decimal(100), Decimal(20))
                await monitor.scan_once()
                self.assertEqual(scan.await_count, 5)
                self.assertEqual(notices.health("owner"), {"pending": 1})
                self.assertIsNotNone(issue(journal, "XRP/USDT", active))
                self.assertEqual(journal.telegram.claim_send("owner", now, session_only=True), pending)

            with closing(journal.connect()) as db:
                states = dict(db.execute("SELECT symbol, status FROM live_setups"))
                self.assertEqual(set(states.values()), {"active"})
                self.assertEqual(sessions.weekly_target_level(db, "owner", "okx", week_start=week), 5)
                self.assertEqual(db.execute("SELECT reached_at FROM live_weekly_targets").fetchone()[0], now)
                notice = json.loads(db.execute(
                    "SELECT payload FROM trade_notices WHERE route='owner' AND identity=?",
                    (f"weekly-target:okx:{int(week)}:5:v2",),
                ).fetchone()[0])
                self.assertIn("Недельная цель +5% достигнута", notice["text"])
                self.assertIn("+5.00% от бюджета первой сессии недели", notice["text"])
                self.assertIn("Продолжаем?", notice["text"])
                self.assertEqual(notice["choices"], [
                    ["Да, продолжаем", f"wgoal:continue:{active.id}:{int(week)}:5:v2"],
                    ["Нет, завершить", f"wgoal:stop:{active.id}:{int(week)}:5:v2"],
                ])

            journal.telegram.finish_send(sending["id"], DeliveryResult("sent", message_id=11), now)
            self.assertIsNone(journal.telegram.claim_update("owner", now))

            journal, sessions, notices, monitor = runtime()
            sessions.handle("owner", 10, "/stop", as_of=now + 1)
            second_session = start_session(sessions, now + 1, 11)
            self.assertNotEqual(second_session.id, active.id)
            with (
                patch("news_live.time.time", return_value=now + 1),
                patch("news_live.verified_weekly_profit", return_value=(Decimal(100), Decimal(10))),
                patch("news_live.fetch_discovery_news", new=AsyncMock(return_value=([], {}))),
                patch("news_live.emit"),
                source_fixture(monitor),
                patch.object(monitor, "scan_symbols", new=AsyncMock(return_value=())) as scan,
            ):
                await monitor.scan_once()
                scan.assert_awaited_once()
                self.assertEqual(notices.health("owner"), {"pending": 1})
                self.assertIsNotNone(issue(journal, "DOT/USDT", second_session, now + 1))

            tomorrow = now + 120
            sessions.handle("owner", 20, "/stop", as_of=tomorrow)
            next_session = start_session(sessions, tomorrow, 21)
            self.assertIsNotNone(issue(journal, "ADA/USDT", next_session, tomorrow))
            monday = tomorrow + 86400
            with patch("news_live.verified_weekly_profit", return_value=(Decimal(100), Decimal(11))) as profit:
                monitor.update_weekly_target(next_session, as_of=tomorrow)
                monitor.update_weekly_target(next_session, as_of=monday)
                profit.assert_not_called()
                self.assertEqual(notices.health("owner"), {"pending": 1})
                new_week = start_session(sessions, monday, 31)
                monitor.update_weekly_target(new_week, as_of=monday)
                profit.assert_called_once()
                self.assertEqual(notices.health("owner"), {"pending": 2})

    async def test_connected_wallet_is_checked_before_cards_and_filters_unfunded_quotes(self):
        now = time.time()
        symbols = ("BTC/USDT", "ETH/USDC", "SOL/EUR")
        options = SimpleNamespace(venue="okx", symbols=symbols)
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            sessions = SessionJournal(journal.connect)
            for index, value in enumerate(("/start", "OKX, 100 USDT, 1ч", "Нет активов", "Начать"), 1):
                sessions.handle("owner", index, value, as_of=now)
            event = journal.observe(release(now))
            assert event is not None
            publisher = TelegramPublisher(Mock(), 42, "owner", journal.telegram)
            snapshot = SimpleNamespace(available_by_asset=(("USDT", Decimal(20)), ("USDC", Decimal(3))))
            reader = SimpleNamespace(wallet=AsyncMock(side_effect=[FillHistoryUnavailable("timeout"), snapshot]))
            market = Mock(spec=Market, exchange="okx")
            market.instrument_rules = AsyncMock(side_effect=lambda symbol: InstrumentRules(
                "okx", symbol, symbol.replace("/", "-"), symbol.split("/")[0], symbol.split("/")[1],
                Decimal("0.01"), Decimal("0.001"), Decimal("0.001"), None, min_notional=Decimal(5),
            ))
            monitor = LiveMonitor(None, None, journal, options, publisher=publisher, technical_fee_rate=0.001,
                                  sessions=sessions, markets={"okx": market},
                                  position_ops=Mock(spec=PositionOperations, readers={"okx": reader}, ledger=ExecutionLedger(journal.connect)))
            monitor.listed_news = {(event["id"], event["revision"])}
            candidates = [(event, symbol, {"setup": {"symbol": symbol}, "market": {}}) for symbol in symbols]
            quotes = {symbol: Quote(symbol, "okx", 99.99, 100, 10, 10, now) for symbol in symbols}

            async def price(_market, setup, _fee, *, quote=None):
                return {**technical_plan(now), "quote_asset": setup["symbol"].split("/")[1]}, ""

            with (
                patch.object(monitor, "technical_history", return_value={
                    (symbol, "fed", BASELINE): ExecutionExpectancy(50, 50, 26, 0.8, 0.2, "supported") for symbol in symbols
                }),
                patch("news_live.load_fresh_quotes", new=AsyncMock(return_value=quotes)) as load_quotes,
                patch("news_live.refresh_technical_setup", new=AsyncMock(side_effect=price)),
                patch("live_delivery.send_signal", new=AsyncMock(
                    return_value=DeliveryResult("sent", message_id=3),
                )) as send,
                patch("news_live.emit"),
                patch("live_delivery.emit"),
            ):
                await monitor.publish_technical_setups(candidates)
                load_quotes.assert_not_awaited()
                send.assert_not_awaited()
                await monitor.publish_technical_setups(candidates)

            self.assertEqual(reader.wallet.await_count, 2)
            reader.wallet.assert_awaited_with(include_funding=False)
            send.assert_awaited_once()
            assert send.await_args is not None
            self.assertEqual(send.await_args.args[2]["symbol"], "BTC/USDT")

    async def test_thirty_qualified_cards_fit_inside_five_minutes(self):
        now = time.time()
        symbols = [f"ASSET{i:02}/USDT" for i in range(42)]
        options = SimpleNamespace(venue="okx", symbols=symbols)
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            event = journal.observe(release(now))
            assert event is not None
            publisher = TelegramPublisher(Mock(), 42, "owner", journal.telegram)
            monitor = LiveMonitor(None, None, journal, options, publisher=publisher, technical_fee_rate=0.001)
            monitor.listed_news = {(event["id"], event["revision"])}
            candidates = [(event, symbol, {"setup": {"symbol": symbol, "score": 100 - i}, "market": {}})
                          for i, symbol in enumerate(symbols)]
            current = now

            async def quote_batch(_market, requested):
                return {symbol: Quote(symbol, "okx", 99.99, 100, 10, 10, current) for symbol in requested}

            async def price(_market, setup, _fee, *, quote=None):
                return {**technical_plan(current), "stressed_ratio": 1 + symbols.index(setup["symbol"]) / 10}, ""

            with (
                patch("news_live.time.time", side_effect=lambda: current),
                patch("news_live.load_fresh_quotes", new=AsyncMock(side_effect=quote_batch)),
                patch("news_live.refresh_technical_setup", new=AsyncMock(side_effect=price)) as checked,
                patch("live_delivery.send_signal", new=AsyncMock(return_value=DeliveryResult("sent", message_id=3))),
                patch("live_delivery.edit_signal", new=AsyncMock(return_value=DeliveryResult("sent", message_id=3))),
                patch("news_live.emit"),
                patch("live_delivery.emit"),
            ):
                for elapsed in (0, 60, 120, 180, 240):
                    current = now + elapsed
                    await monitor.publish_technical_setups(candidates)
                    for second in range(1, 10):
                        current = now + elapsed + second
                        await publisher.flush()
            self.assertGreaterEqual(checked.await_count, len(symbols))
            self.assertEqual(journal.telegram.counts(), {"sent": 30})

    async def test_continuous_scanner_runs_again_while_review_is_waiting(self):
        review_started = asyncio.Event()
        scan_continued = asyncio.Event()
        stop_review = asyncio.Event()
        options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], team=True, once=False, all_pairs=False,
                                  manual_replies=False, collect_market_evidence=False, daily_risk_cap=None,
                                  interval=0.01)
        monitor = LiveMonitor(None, None, None, options)
        scan_count = 0

        async def scan(*, background_reviews=False):
            nonlocal scan_count
            self.assertTrue(background_reviews)
            scan_count += 1
            if scan_count == 1:
                monitor.schedule_reviews(["first"])
            elif review_started.is_set():
                scan_continued.set()

        async def review(_candidates, *, history_snapshot):
            review_started.set()
            await stop_review.wait()

        with (
            patch("news_live.LiveMonitor", return_value=monitor),
            patch.object(monitor, "scan_once", side_effect=scan),
            patch.object(monitor, "review_ranked", side_effect=review),
        ):
            service = asyncio.create_task(run_monitor(options, None))
            try:
                await asyncio.wait_for(scan_continued.wait(), timeout=2)
                self.assertGreaterEqual(scan_count, 2)
            finally:
                service.cancel()
                await asyncio.gather(service, return_exceptions=True)

    async def test_technical_mode_starts_commands_alongside_scanner_without_trade_slots(self):
        options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], team=False, once=False, all_pairs=False,
                                  manual_replies=False, collect_market_evidence=False, daily_risk_cap=None,
                                  technical_signals=True, setup_fee_rate=0.001, interval=0.01)
        monitor = SimpleNamespace(sampler=None, samplers={}, scan_once=AsyncMock())
        publisher = SimpleNamespace(bot=object(), chat_id=1234, route="owner", run=AsyncMock())
        commands_started = asyncio.Event()

        async def commands(*args):
            self.assertEqual(args[:4], (publisher.bot, publisher.chat_id, publisher.route, None))
            commands_started.set()

        with (
            patch("news_live.LiveMonitor", return_value=monitor),
            patch("news_live.run_replies", new=AsyncMock(side_effect=commands)),
        ):
            service = asyncio.create_task(run_monitor(options, None, publisher))
            try:
                await asyncio.wait_for(commands_started.wait(), timeout=1)
                monitor.scan_once.assert_awaited()
            finally:
                service.cancel()
                await asyncio.gather(service, return_exceptions=True)

    async def test_background_review_keeps_only_latest_waiting_batch(self):
        started = asyncio.Event()
        allow_first_to_finish = asyncio.Event()
        latest_started = asyncio.Event()
        options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"])
        monitor = LiveMonitor(None, None, None, options)
        reviewed = []

        async def review(candidates, *, history_snapshot):
            reviewed.append((candidates, history_snapshot))
            if candidates == ["first"]:
                started.set()
                await allow_first_to_finish.wait()
            else:
                latest_started.set()

        with patch.object(monitor, "review_ranked", side_effect=review):
            worker = asyncio.create_task(monitor.review_loop())
            try:
                monitor.schedule_reviews(["first"])
                await asyncio.wait_for(started.wait(), timeout=1)
                monitor.schedule_reviews(["superseded"])
                monitor.cached_history = [{"new": True}]
                monitor.schedule_reviews(["latest"])
                allow_first_to_finish.set()
                await asyncio.wait_for(latest_started.wait(), timeout=1)
                self.assertEqual(reviewed, [(["first"], []), (["latest"], [{"new": True}])])
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

    async def test_queued_expired_release_skips_quote_and_team(self):
        options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], team=True, max_reviews_per_scan=1)
        monitor = LiveMonitor(None, None, None, options)
        monitor.listed_news = {("event", "r1")}
        event = {"id": "event", "revision": "r1", "published_at": time.time() - 7200}
        row = {"event": event, "symbol": "BTC/USDT", "draft": {}, "stats": {}}
        with (
            patch.object(monitor, "watch") as watch,
            patch.object(monitor, "current_plan") as plan,
            patch.object(monitor, "review") as review,
        ):
            await monitor.review_ranked([row], history_snapshot=monitor.cached_history)
            watch.assert_called_once_with(event, "BTC/USDT", "release_window_expired")
            plan.assert_not_called()
            review.assert_not_called()

    async def test_release_expiring_during_precheck_skips_team(self):
        now = time.time()
        options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], team=True, max_reviews_per_scan=1,
                                  history_file=None)
        journal = SimpleNamespace(has_review=Mock(return_value=False), claim_review=Mock())
        monitor = LiveMonitor(None, None, journal, options)
        monitor.listed_news = {("event", "r1")}
        event = {"id": "event", "revision": "r1", "published_at": now - 5399}
        row = {"event": event, "symbol": "BTC/USDT", "draft": {}, "stats": {}}
        with (
            patch("news_live.time.time", return_value=now) as clock,
            patch.object(monitor, "watch") as watch,
            patch.object(monitor, "review") as review,
        ):
            async def plan(*_):
                clock.return_value = now + 2
                return {}, None, ""

            with patch.object(monitor, "current_plan", side_effect=plan):
                await monitor.review_ranked([row], history_snapshot=monitor.cached_history)
            watch.assert_called_once_with(event, "BTC/USDT", "release_window_expired")
            journal.claim_review.assert_not_called()
            review.assert_not_called()

    async def test_catalog_error_does_not_preserve_obsolete_history(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], history_file=None)
            monitor = LiveMonitor(None, None, journal, options, all_pairs=True)
            monitor.cached_history = [{"old": True}]
            with (
                patch.object(monitor, "refresh_sources", new=AsyncMock(return_value=([], {}, set()))),
                patch("news_live.fetch_discovery_news", new=AsyncMock(return_value=([], {}))),
                patch.object(monitor, "scan_symbols", new=AsyncMock(side_effect=MarketError("unavailable"))),
                patch("news_live.emit"),
            ):
                await monitor.scan_once(background_reviews=True)
            self.assertEqual(monitor.cached_history, [])

    async def test_catalog_checks_reference_pairs_each_scan_and_rotates_every_other_pair(self):
        priority = ("BTC/USDT", "ETH/USDT", "SOL/USDT")
        rotating = tuple(f"TEST{i}/USDT" for i in range(130))
        catalog = (*rotating[:9], priority[0], *rotating[9:37], priority[1], priority[2], *rotating[37:])
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"])
            monitor = LiveMonitor(None, None, journal, options, all_pairs=True)
            universe = AsyncMock(return_value=["ABSENT/USDT", "SOL/USDT", "BTC/USDT"])
            with (
                patch.object(monitor.market, "spot_symbols", new=AsyncMock(return_value=catalog)),
                patch.object(monitor.market, "universe", new=universe),
            ):
                batches = [await monitor.scan_symbols() for _ in range(4)]
            universe.assert_awaited_once()
            self.assertEqual(monitor.catalog_size, len(catalog))
            self.assertEqual([batch[:3] for batch in batches], [priority] * 4)
            self.assertEqual([len(batch) for batch in batches], [64, 64, 11, 64])
            self.assertTrue(all(len(set(batch)) == len(batch) for batch in batches))
            self.assertEqual(tuple(pair for batch in batches[:3] for pair in batch[3:]), rotating)
            self.assertEqual(batches[0], batches[3])

    async def test_catalog_checks_available_reference_pairs_only(self):
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"])
            monitor = LiveMonitor(None, None, journal, options, all_pairs=True)
            get_symbols = AsyncMock(side_effect=[("ETH/USDT",), ("OTHER/USDT", "ETH/USDT"), ()])
            with (
                patch.object(monitor.market, "spot_symbols", new=get_symbols),
                patch.object(monitor.market, "universe", new=AsyncMock(side_effect=MarketError("ticker unavailable"))),
            ):
                self.assertEqual(await monitor.scan_symbols(), ("ETH/USDT",))
                self.assertEqual(await monitor.scan_symbols(), ("ETH/USDT", "OTHER/USDT"))
                self.assertEqual(await monitor.scan_symbols(), ())

    async def test_scan_prioritizes_verified_related_pairs_and_reports_catalog_and_reaction_coverage(self):
        now = time.time()
        events = [
            {"id": "fed", "revision": "v1", "title": "FOMC statement", "source": "fed",
             "url": "https://www.federalreserve.gov/newsevents/pressreleases/example.htm",
             "published_at": now - 360, "known_at": now - 350},
            {"id": "un", "revision": "v1", "title": "UN ceasefire statement mentions Bitcoin", "source": "unpress",
             "url": "https://press.un.org/en/2026/sc16518.doc.htm",
             "published_at": now - 350, "known_at": now - 350},
        ]
        related = ("ETH/USDC", "BTC/EUR")
        catalog = ("BTC/USDT", "ETH/USDT", *(f"A{number}/USDT" for number in range(70)), *related)
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "live.sqlite3")
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], history_file=None, team=False, budget=None)
            monitor = LiveMonitor(None, None, journal, options, all_pairs=True)
            available = {("fed", "v1")}
            transport = {"fed": {"transport": "primary_rss", "verification_age_seconds": 1}}
            with (
                patch.object(monitor, "refresh_sources", new=AsyncMock(return_value=([], {"fed": "ok"}, available))),
                patch("news_live.fetch_discovery_news", new=AsyncMock(return_value=([], {}))),
                patch("news_live.source_transport_status", return_value=transport, create=True),
                patch.object(journal, "current_news", return_value=events),
                patch.object(monitor.market, "spot_symbols", new=AsyncMock(return_value=catalog)),
                patch.object(monitor.market, "universe", new=AsyncMock(return_value=[])),
                patch("news_live.analyze_reaction",
                      new=AsyncMock(return_value=(None, "benchmark_unavailable", None, ""))) as observe,
                patch("news_live.emit") as output,
            ):
                await monitor.scan_once()
            checked = tuple(call.args[1] for call in observe.await_args_list)
            self.assertEqual(checked[:4], ("BTC/USDT", "ETH/USDT", *related))
            scan = next(call.args[0] for call in output.call_args_list if call.args[0]["type"] == "scan")
            self.assertEqual(scan["source_transports"], transport)
            self.assertEqual(scan["catalog_coverage"]["checked"], 64)
            self.assertEqual(scan["catalog_coverage"]["available"], len(catalog))
            self.assertEqual(scan["catalog_coverage"]["verified_events"], 1)
            coverage = next(call.args[0] for call in output.call_args_list
                            if call.args[0]["type"] == "scan_market_coverage")
            self.assertEqual(coverage["checked"], 64)
            self.assertEqual(coverage["unavailable"], {"benchmark_unavailable": 64})

    async def test_closed_candle_cache_reloads_at_boundary_and_retries_stale_and_failed_frames(self):
        close = 1_800_000_000

        def frame(opened):
            return pd.DataFrame({"ts": [pd.Timestamp(opened, unit="s", tz="UTC")]})

        stale = frame(close - 600)
        current = frame(close - 300)
        next_frame = frame(close)
        fetch = AsyncMock(side_effect=[stale, MarketError("temporarily unavailable"), current, next_frame])
        market = ScanMarket(SimpleNamespace(exchange="okx", quote=None, candles=fetch))
        with patch("news_live.time.time", return_value=close + 1) as clock:
            self.assertIs(await market.candles("BTC/USDT", "5m", 50), stale)
            market.begin_scan()
            with self.assertRaises(MarketError):
                await market.candles("BTC/USDT", "5m", 50)
            market.begin_scan()
            self.assertIs(await market.candles("BTC/USDT", "5m", 50), current)
            clock.return_value = close + 240
            market.begin_scan()
            self.assertIs(await market.candles("BTC/USDT", "5m", 50), current)
            clock.return_value = close + 300
            market.begin_scan()
            self.assertIs(await market.candles("BTC/USDT", "5m", 50), next_frame)
        self.assertEqual(fetch.await_count, 4)

    async def verify_flow(self, *, history_supported=True, revised=False, team_complete=True, telegram=False,
                          symbols=("BTC/USDT",), stale_symbol=None, manual_replies=False, history_changed=False,
                          source_lost_on_final_quote=False, scale_by_symbol=None, expire_once_symbol=None,
                          refreshed_scale=None):
        now = time.time()
        initial = release(now)
        updated = release(now + 1800, "r2")
        rows = team_results()
        if not team_complete:
            rows.pop()
        stats = {"status": "supported" if history_supported else "watch", "reason": "outcome_statistics",
                 "recent_mean_stressed_net_r": 0.1, "day_count": 20}
        plan = {
            "strategy": "trend_v1", "price": 101.0, "stop": 90.0, "tp1": 112.0, "tp2": 123.0,
            "ratio": 1.4, "entry_min": 98.0, "entry_max": 103.0, "quote_observed_at": now,
            "loss": 1.2, "qty": 0.1, "reward": 1.68,
        }
        steps = []
        planned_symbols = []

        async def sources(*_args):
            steps.append("source")
            return [updated if revised and steps.count("source") > 1 else initial], {"fed": "ok"}

        async def analyze(_market, symbol, _event_known_at, *, want_candidate):
            self.assertTrue(want_candidate)
            steps.append("chart")
            return reaction(), "", {"setup": {"symbol": symbol}, "market": {"move": 0.025, "symbol": symbol}}, ""

        def assess(*_args, **kwargs):
            self.assertLessEqual(kwargs["before"], kwargs["as_of"])
            steps.append("math")
            return {**stats, "lower_stressed_net_r": 0.1 + 0.01 * symbols.index(kwargs["symbol"])}

        async def review(_session, evidence, **_kwargs):
            self.assertEqual(evidence["mode"], "live")
            self.assertNotIn("qty", evidence["market"]["plan"])
            steps.append("agents")
            if history_changed:
                monitor.cached_history = [{"changed": True}]
            return rows

        async def refresh(_market, setup, _budget, _fee_rate):
            steps.append("quote")
            symbol = setup["symbol"]
            planned_symbols.append(symbol)
            if source_lost_on_final_quote and steps.count("quote") == 2:
                monitor.listed_news.clear()
            if symbol == stale_symbol:
                return None, "quote_stale"
            stamp = time.time()
            scale = (scale_by_symbol or {}).get(symbol, 1.0)
            expiry = stamp + 5
            if symbol == expire_once_symbol:
                if planned_symbols.count(symbol) == 1:
                    expiry = stamp - 1
                elif refreshed_scale is not None:
                    scale = refreshed_scale
            return {**plan, **{field: plan[field] * scale for field in ("qty", "loss", "reward")},
                    "quote_observed_at": stamp, "valid_until": expiry}, ""

        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            options = SimpleNamespace(venue="okx", symbols=symbols, budget=300.0, fee_rate=0.001, risk_cap=2.0,
                                      team=True, concurrency=50, history_file=None, portfolio_file=None,
                                      max_reviews_per_scan=2 if manual_replies else 1, allocation_slots=len(symbols))
            publisher = TelegramPublisher(object(), 1234, "owner", db.telegram,
                                          slots=db.slots if manual_replies else None) if telegram else None
            monitor = LiveMonitor(None, None, db, options, publisher=publisher, manual_replies=manual_replies)
            with (
                patch("news_live.fetch_official_news", new=AsyncMock(side_effect=sources)),
                patch("news_live.fetch_discovery_news", new=AsyncMock(return_value=([], {}))),
                patch("news_live.analyze_reaction", new=AsyncMock(side_effect=analyze)),
                patch("news_live.assess_recorded_history", side_effect=assess),
                patch("news_live.analyze_team", new=AsyncMock(side_effect=review)),
                patch("news_live.refresh_plan", new=AsyncMock(side_effect=refresh)),
                patch("live_delivery.send_signal",
                      new=AsyncMock(return_value=DeliveryResult("sent", message_id=42))) as send,
                patch("live_delivery.emit"),
                patch("news_live.emit") as output,
            ):
                await monitor.scan_once()
                if manual_replies:
                    await monitor.scan_once()
            if (telegram and history_supported and not revised and team_complete
                    and not history_changed and not source_lost_on_final_quote):
                send.assert_awaited_once()
                assert send.await_args is not None
                self.assertEqual(send.await_args.args[1], 1234)
            else:
                send.assert_not_awaited()
            with closing(db.connect()) as connection:
                tables = {row["name"] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                self.assertEqual(tables, {
                    "official_headlines", "news_reviews", "live_signals", "market_reactions", "discovery_headlines",
                    "telegram_deliveries", "live_manual_slots", "live_setups",
                    "market_quote_samples", "market_quote_checks", "market_entry_observations",
                })
            return steps, [call.args[0] for call in output.call_args_list], db.report()

    async def test_signal_requires_ordered_chain_and_keeps_no_paper_positions(self):
        steps, output, report = await self.verify_flow()
        self.assertEqual(steps, ["source", "chart", "math", "quote", "agents", "source", "quote"])
        signal = next(item for item in output if item["type"] == "live_signal")
        self.assertEqual(signal["evidence"]["completed_agents"], 50)
        self.assertGreater(signal["plan"]["stressed_loss_usdt"], signal["plan"]["loss"])
        self.assertEqual(signal["plan"]["entry_max"], signal["plan"]["price"])
        self.assertLess(signal["plan"]["stressed_ratio"], signal["plan"]["ratio"])
        self.assertEqual(report["finished_reviews"], 1)
        self.assertEqual(report["signals"], {"active": 1})

    async def test_missing_history_does_not_call_agents(self):
        steps, output, _ = await self.verify_flow(history_supported=False)
        self.assertEqual(steps, ["source", "chart", "math"])
        self.assertEqual([row["type"] for row in output if row["type"] not in {"scan", "scan_market_coverage"}],
                         ["market_reaction", "watch"])

    async def test_reviewed_signal_is_delivered_to_telegram(self):
        _, _, report = await self.verify_flow(telegram=True)
        self.assertEqual(report["telegram_deliveries"], {"sent": 1})

    async def test_changed_history_during_review_blocks_delivery(self):
        _, output, report = await self.verify_flow(telegram=True, history_changed=True)
        self.assertEqual(output[-1]["reason"], "history_changed_during_review")
        self.assertEqual(report["telegram_deliveries"], {})

    async def test_release_lost_while_waiting_for_final_quote_blocks_delivery(self):
        _, output, report = await self.verify_flow(telegram=True, source_lost_on_final_quote=True)
        self.assertEqual(output[-1]["reason"], "release_changed_during_review")
        self.assertEqual(report["telegram_deliveries"], {})

    async def test_one_signal_waits_for_manual_reply_after_both_pairs_are_ranked(self):
        steps, output, _ = await self.verify_flow(symbols=("BTC/USDT", "ETH/USDT"), telegram=True,
                                                manual_replies=True)
        ranking = next(item for item in output if item["type"] == "candidate_ranking")
        self.assertEqual(ranking["ranked"], 2)
        self.assertEqual(steps.count("agents"), 1)
        self.assertEqual(steps.count("chart"), 4)
        signals = [item for item in output if item["type"] == "live_signal"]
        self.assertEqual(len(signals), 1)
        self.assertTrue(signals[0]["reply_required"])
        manual = next(item for item in output if item["type"] == "manual_queue")
        self.assertEqual(manual["status"], "waiting_for_reply")

    async def test_ranks_all_sixteen_pairs_before_requesting_quotes_or_agents(self):
        symbols = tuple(f"ASSET{index}/USDT" for index in range(16))
        steps, output, _ = await self.verify_flow(symbols=symbols, stale_symbol=symbols[-1])
        self.assertEqual(steps[:33], ["source", *(["chart"] * 16), *(["math"] * 16)])
        self.assertEqual(steps[33:], ["quote"] * 16 + ["agents", "source", "quote"])
        ranking = next(item for item in output if item["type"] == "candidate_ranking")
        self.assertEqual(ranking["ranked"], 16)
        self.assertEqual(ranking["top"][0]["symbol"], symbols[-1])
        alert = next(item for item in output if item["type"] == "live_signal")
        self.assertEqual(alert["symbol"], symbols[-2])

    async def test_prefers_larger_stressed_profit_at_current_position_size(self):
        symbols = "BTC/USDT", "ETH/USDT"
        _, output, _ = await self.verify_flow(symbols=symbols,
                                              scale_by_symbol={symbols[0]: 1.25, symbols[1]: 0.5})
        historical_rank = next(item for item in output if item["type"] == "candidate_ranking")
        alert = next(item for item in output if item["type"] == "live_signal")
        self.assertEqual(historical_rank["top"][0]["symbol"], symbols[1])
        self.assertEqual(alert["symbol"], symbols[0])
        self.assertAlmostEqual(alert["plan"]["loss"], 1.5)

    async def test_refreshes_winning_plan_if_quote_expires_during_comparison(self):
        symbols = "BTC/USDT", "ETH/USDT"
        steps, output, _ = await self.verify_flow(symbols=symbols, expire_once_symbol=symbols[1])
        self.assertEqual(steps.count("quote"), 4)
        self.assertEqual(next(item for item in output if item["type"] == "live_signal")["symbol"], symbols[1])

    async def test_reconsiders_priority_when_refreshed_size_falls(self):
        symbols = "BTC/USDT", "ETH/USDT"
        _, output, _ = await self.verify_flow(symbols=symbols, expire_once_symbol=symbols[1],
                                              refreshed_scale=0.5)
        self.assertEqual(next(item for item in output if item["type"] == "live_signal")["symbol"], symbols[0])

    async def test_tries_next_batch_when_first_sixteen_have_no_viable_plan(self):
        options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], team=True, max_reviews_per_scan=1,
                                  history_file=None)
        journal = SimpleNamespace(has_review=Mock(return_value=False), claim_review=Mock(return_value=True))
        monitor = LiveMonitor(None, None, journal, options, all_pairs=True)
        event = {"id": "event", "revision": "r1", "published_at": time.time() - 600}
        monitor.listed_news = {("event", "r1")}
        symbols = [f"ASSET{index}/USDT" for index in range(17)]
        candidates = [
            {"event": event, "symbol": symbol, "draft": {},
             "stats": {"lower_stressed_net_r": 0.15, "recent_mean_stressed_net_r": 0.18, "day_count": 20}}
            for symbol in symbols
        ]
        plan = {"loss": 0.5, "quote_observed_at": time.time()}
        drafts = [(None, None, "no_book")] * 16 + [(plan, None, "")]
        with (
            patch.object(monitor, "current_plan", new=AsyncMock(side_effect=drafts)) as price,
            patch.object(monitor, "watch"),
            patch.object(monitor, "review", new=AsyncMock()) as review,
        ):
            await monitor.review_ranked(candidates, history_snapshot=monitor.cached_history)
            self.assertEqual(price.await_count, 17)
            review.assert_awaited_once()
            assert review.await_args is not None
            self.assertEqual(review.await_args.args[1], symbols[-1])

    async def test_release_correction_after_agents_suppresses_signal(self):
        steps, output, report = await self.verify_flow(revised=True, telegram=True)
        self.assertEqual(steps, ["source", "chart", "math", "quote", "agents", "source"])
        self.assertEqual(output[-1]["reason"], "release_changed_during_review")
        self.assertEqual(report["signals"], {})
        self.assertEqual(report["telegram_deliveries"], {})

    async def test_incomplete_team_suppresses_signal(self):
        steps, output, report = await self.verify_flow(team_complete=False)
        self.assertEqual(steps, ["source", "chart", "math", "quote", "agents"])
        self.assertEqual(output[-1]["reason"], "agent_team_incomplete")
        self.assertEqual(report["signals"], {})

    async def test_negative_energy_reaction_is_measured_without_budget_or_model(self):
        headline = replace(release(time.time(), source="eia"), title="Crude oil inventories increase")
        uncatalogued = replace(headline, id="another-release", title="Monthly statistical report released")
        media_report = replace(headline, id="media", source="bbc_world", publisher="BBC World",
                               title="Ceasefire reported", url="https://www.bbc.co.uk/news/articles/example")
        with TemporaryDirectory() as root:
            db = LiveJournal(Path(root) / "live.sqlite3")
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT", "ETH/USDT"], budget=None,
                                      team=False, history_file=None)
            monitor = LiveMonitor(None, None, db, options)
            with (
                patch("news_live.fetch_official_news",
                      new=AsyncMock(return_value=([headline, uncatalogued], {"eia": "ok"}))),
                patch("news_live.fetch_discovery_news",
                      new=AsyncMock(return_value=([media_report], {"bbc_world": "ok"}))),
                patch("news_live.analyze_reaction", new=AsyncMock(
                    return_value=(reaction("down"), "", None, ""),
                )) as observations,
                patch("news_live.emit") as output,
            ):
                await monitor.scan_once()
                await monitor.scan_once()
            self.assertTrue(observations.await_args_list)
            self.assertTrue(all(call.kwargs["want_candidate"] is False for call in observations.await_args_list))
            updates = [call.args[0] for call in output.call_args_list if call.args[0]["type"] == "market_reaction"]
            self.assertEqual(len(updates), 4)
            self.assertEqual({row["family"] for row in updates}, {"energy_supply", "uncatalogued"})
            self.assertEqual(updates[0]["direction"], "down")
            self.assertEqual(updates[0]["vs_btc_percentage_points"], -2.0)
            report = db.report()
            self.assertEqual(report["reactions"], 4)
            self.assertEqual(report["signals"], {})
            self.assertEqual(report["news"], 2)
            self.assertEqual(report["discovery_candidates"][0]["event_id"], "media")
            self.assertFalse(report["discovery_candidates"][0]["confirmed"])

    async def test_quote_evidence_collects_candidates_without_spending_or_ordering(self):
        now = time.time()
        with TemporaryDirectory() as root:
            journal = LiveJournal(Path(root) / "signals.sqlite3")
            event = journal.observe(release(now))
            options = SimpleNamespace(venue="okx", symbols=["BTC/USDT"], budget=None)
            monitor = LiveMonitor(None, None, journal, options, collect_market_evidence=True)
            collector = AsyncMock(return_value=1)
            with (
                patch("news_live.analyze_reaction", new=AsyncMock(return_value=(reaction(), "", {"setup": {}}, ""))),
                patch("news_live.assess_recorded_history") as fills,
                patch.object(monitor.sampler, "collect", collector),
                patch("news_live.emit"),
            ):
                candidates = await monitor.scan_event(monitor.market, event, [], options.symbols)
            self.assertEqual(candidates, [])
            fills.assert_not_called()
            collector.assert_awaited_once_with(event, "us_monetary_policy", ["BTC/USDT"])
            self.assertEqual(journal.report()["signals"], {})
            self.assertEqual(journal.report()["market_quote_evidence"]["samples"], 0)

    def test_veto_and_majority_are_enforced(self):
        rows = team_results()
        for row in rows[:25]:
            row["decision"] = "watch"
        self.assertEqual(review_verdict(rows), "agent_support_below_majority")
        rows[0]["decision"] = "veto"
        self.assertEqual(review_verdict(rows), "agent_veto")

import json
import unittest
from contextlib import closing
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from live_account_risk import AccountRiskBook, moscow_day_start
from live_execution_ledger import ExecutionLedger, Fill
from live_fx import FxLeg, HistoricalRate
from live_position_ops import PositionOperations
from live_position_report import (
    daily_target_report,
    position_statistics,
    record_depth_mark,
    record_session_window_mark,
    session_window_report,
    verified_daily_profit,
    verified_weekly_profit,
    weekly_target_report,
)
from live_session import Session, SessionJournal
from live_telegram import MARKET_CHART_SOURCE
from news_live import LiveJournal


class PositionReportTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.journal = LiveJournal(Path(folder) / "live.sqlite3")
        self.ledger = ExecutionLedger(self.journal.connect)
        self.session = Session(1, "ended", Decimal(500), 100.0, 200.0, "okx")
        self.next_id = 1
        AccountRiskBook(self.journal.connect)
        with closing(self.journal.connect()) as db, db:
            db.execute("""CREATE TABLE signal_owner_skips(
                route TEXT NOT NULL, signal TEXT NOT NULL, stamp REAL NOT NULL, PRIMARY KEY(route,signal)
            )""")

    def card(self, signal, *, issued=101.0, sent: float | None = 102.0, expires=125.0, state="sent", session=1, venue="okx",
             route="owner", status="active", published=None, quoted=None, price=None, symbol="BTC/USDT"):
        payload = {"session_id": session, "published_at": published,
                   "plan": {"quote_observed_at": quoted, "price": price, "quote_asset": symbol.split("/")[1]}}
        with closing(self.journal.connect()) as db, db:
            db.execute("""INSERT INTO live_setups(id,event_id,revision,source,venue,symbol,issued_at,
                expires_at,status,payload) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                       (signal, signal, "r", "official", venue, symbol, issued, expires, status,
                        json.dumps(payload)))
            db.execute("""INSERT INTO telegram_deliveries(signal_id,route,state,next_attempt_at,sent_at)
                VALUES(?,?,?,?,?)""", (signal, route, state, issued, sent))

    def trade(self, signal, steps, *, other_fee=False, session=1):
        for index, (stamp, side, size, price) in enumerate(steps, 1):
            currency = "BNB" if other_fee and index == 1 else "USDT"
            fee = Decimal("-0.1") if currency == "BNB" else Decimal(0)
            identity = str(self.next_id)
            self.next_id += 1
            fill = Fill(identity, identity, side, Decimal(size), Decimal(price), fee, currency, stamp)
            self.ledger.bind("owner", signal, session, "okx", "BTC/USDT", "acct", side, [fill])

    def report(self, *, marks=None):
        return position_statistics(self.ledger, "owner", venue="okx", session=self.session,
                                   as_of=270.0, marks=marks or {})

    def test_reports_cutoff_and_later_sales_with_flow_chronology(self):
        self.card("one")
        self.card("two")
        self.trade("one", [(105, "buy", 2, 100), (130, "sell", 1, 120), (230, "sell", 1, 90)])
        self.trade("two", [(110, "buy", 1, 100), (160, "sell", 1, 85)])
        rendered = self.report()
        self.assertIn("До конца сессии", rendered)
        self.assertIn("+5 USDT", rendered)
        self.assertIn("После срока сессии", rendered)
        self.assertIn("-10 USDT", rendered)
        self.assertIn("Просадка по подтверждённым продажам 15 USDT", rendered)

    def test_keeps_owner_skips_expired_and_delivery_uncertainty_separate(self):
        self.card("skip")
        self.card("expired")
        self.card("cancelled", status="cancelled")
        self.card("rejected", sent=None, state="rejected")
        self.card("uncertain", sent=None, state="unconfirmed")
        self.card("elsewhere", venue="binance")
        self.card("other-person", route="other")
        self.card("different-session", session=2)
        self.card("position")
        self.trade("position", [(110, "buy", 1, 100)], other_fee=True)
        with closing(self.journal.connect()) as db, db:
            db.execute("INSERT INTO signal_owner_skips VALUES('owner','skip',111)")
            db.execute("INSERT INTO signal_owner_skips VALUES('owner','rejected',111)")
        rendered = self.report(marks={"position": (269.0, Decimal(7))})
        self.assertIn("Карточек 6 · доставлено 4 · привязано 1", rendered)
        self.assertIn("Пропущено владельцем 1 · истекло без связи 1 · отменено 1", rendered)
        self.assertIn("Доля пропусков владельцем 25.0% (1/4 доставленных)", rendered)
        self.assertIn("Не доставлено 1 · доставка не подтверждена 1", rendered)
        self.assertIn("Без оценки комиссий 1", rendered)
        self.assertNotIn("+7", rendered)

    def test_unrealized_marks_require_freshness_and_follow_last_confirmed_fill(self):
        self.card("open")
        self.trade("open", [(110, "buy", 1, 100)])
        fresh = self.report(marks={"open": (268.0, Decimal(7))})
        self.assertIn("Оценка открытого PnL +7 USDT · 1/1", fresh)
        for stale in (263.0, 90.0, 271.0):
            with self.subTest(stamp=stale):
                rendered = self.report(marks={"open": (stale, Decimal(7))})
                self.assertNotIn("+7", rendered)
                self.assertIn("Свежие оценки открытых позиций 0/1", rendered)

    def test_uses_only_prospective_reconciled_checked_plan_for_comparison(self):
        self.card("model")
        self.trade("model", [(110, "buy", 1, 100), (120, "sell", 1, 107)])
        with closing(self.journal.connect()) as db, db:
            exact = {"price": "100", "quantity": "1", "stressed_loss": "2", "stressed_ratio": "2"}
            db.execute("INSERT INTO signal_checked_plans VALUES(?,?,?,?,?,?)",
                       ("owner", "model", "first", json.dumps(exact), 104, 105))
            db.execute("INSERT INTO signal_checked_plans VALUES(?,?,?,?,?,?)",
                       ("owner", "model", "later", json.dumps({**exact, "stressed_ratio": "99"}), 114, 115))
        self.assertNotIn("Сопоставимых", self.report())
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE signal_order_links SET reconciled=1 WHERE signal='model'")
        result = self.report()
        self.assertIn("Сопоставимых закрытых карточек 1 · средний сценарий 2.00 R · факт +3.50 R", result)
        self.assertIn("Из них с чистой прибылью 1/1", result)
        self.assertNotIn("99.00 R", result)

    def test_fee_conversion_is_estimate_and_never_mixed_into_exact_drawdown(self):
        self.card("fee")
        self.trade("fee", [(121, "buy", 1, 100), (131, "sell", 1, 120)], other_fee=True)
        position = self.ledger.get("owner", "fee")
        assert position is not None
        historical = HistoricalRate("okx", "BNB", "USDT", Decimal(50), 120.0,
                                    (FxLeg("BNB/USDT", "BNB-USDT", False),))
        self.ledger.set_fee_rate("owner", position, "1", historical)
        result = self.report()
        self.assertIn("сделки с оценкой комиссий ≈+15 USDT", result)
        self.assertNotIn("реализовано +15", result)
        self.assertNotIn("Просадка", result)

    def test_publication_latency_uses_only_known_ordered_timestamps(self):
        self.card("timed", published=99.0, quoted=100.0)
        self.card("legacy")
        self.card("bad-clock", published=110.0, quoted=100.0)
        self.card("chart", published=90.0, quoted=100.0)
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE live_setups SET source=? WHERE id='chart'", (MARKET_CHART_SOURCE,))
        self.trade("timed", [(110, "buy", 1, 100)])
        self.trade("chart", [(110, "buy", 1, 100)])
        result = self.report()
        self.assertIn("Медиана от публикации · до котировки 1.0 с (1) · до доставки 3.0 с (1) "
                      "· до покупки 11.0 с (1)", result)

    def test_compares_weighted_fills_and_actual_base_and_quote_fees_to_the_card(self):
        self.card("eur", symbol="BTC/EUR", price=100)
        self.ledger.bind("owner", "eur", 1, "okx", "BTC/EUR", "acct", "buy", [
            Fill("1", "1", "buy", Decimal(1), Decimal(103), Decimal(-2), "EUR", 110),
            Fill("2", "1", "buy", Decimal(3), Decimal("100.67"), Decimal("-0.1"), "BTC", 111, Decimal(302)),
        ])
        result = self.report()
        self.assertIn("Покрытие задержки до покупки 1/1", result)
        self.assertIn("Отклонение цены входа от карточки +1.25%", result)
        self.assertIn("Отклонение стоимости с комиссиями +4.36%", result)
        self.assertIn("Цена 1/1 · цена и комиссии 1/1", result)

    def test_reports_price_and_fee_coverage_without_guessing_missing_values(self):
        self.card("unpriced")
        self.trade("unpriced", [(110, "buy", 1, 100)])
        self.card("other-fee", price=100)
        self.trade("other-fee", [(110, "buy", 1, 102)], other_fee=True)
        self.card("missing-delivery-time", sent=None, price=100)
        self.trade("missing-delivery-time", [(110, "buy", 1, 99)])
        self.card("future-fill", price=100)
        self.trade("future-fill", [(271, "buy", 1, 99)])
        result = self.report()
        self.assertIn("Подтверждённые покупки 3/4 доставленных", result)
        self.assertIn("Покрытие задержки до покупки 2/3", result)
        self.assertIn("Отклонение цены входа от карточки +2.00%", result)
        self.assertNotIn("Отклонение стоимости с комиссиями", result)
        self.assertIn("Цена 1/3 · цена и комиссии 0/3", result)

    def test_twelve_hour_report_uses_fixed_budget_and_boundary_marks_after_restart(self):
        start = 1_800_000_000.0
        cutoff = start + 12 * 60 * 60
        sessions = SessionJournal(self.journal.connect)
        session = Session(1, "ended", Decimal(500), start, cutoff + 600, "okx")
        PositionOperations(self.ledger, sessions, "owner", {}, {}, self.journal.setup_current)
        with closing(self.journal.connect()) as db, db:
            db.execute("""
                INSERT INTO live_sessions(id,route,phase,budget,venue,started_at,ends_at)
                VALUES(1,'owner','ended','500','okx',?,?)
            """, (start, session.ends_at))
        self.trade("carry", [(start - 100, "buy", 1, 100), (start + 400, "sell", 1, 200)], session=2)
        self.trade("linked", [(start + 10, "buy", 2, 100), (start + 100, "sell", 1, 130)])
        position = self.ledger.get("owner", "linked")
        assert position is not None
        with closing(self.journal.connect()) as db, db:
            record_session_window_mark(db, "owner", position, observed_at=cutoff - 3,
                                       source_at=cutoff - 2, proceeds=Decimal(108))
            record_session_window_mark(db, "owner", position, observed_at=cutoff - 1,
                                       source_at=cutoff + 1, proceeds=Decimal(900))
            record_session_window_mark(db, "owner", position, observed_at=cutoff + 1, proceeds=Decimal(900))
        self.trade("linked", [(cutoff + 20, "sell", 1, 555)])
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE signal_order_links SET reconciled=1")
            db.execute("INSERT INTO execution_sync VALUES('owner','okx','acct',?,?,1,1)", (cutoff + 22, cutoff + 22))
        reopened = ExecutionLedger(self.journal.connect)
        result = session_window_report(reopened, "owner", session=session, as_of=cutoff + 25,
                                       marks={}, read_configured=True)
        self.assertIn("12 ч 00 мин.", result)
        self.assertIn("Бюджет на старте 500 USDT.", result)
        self.assertNotIn("цел", result)
        self.assertIn("Переходящие позиции прежних сессий 1", result)
        self.assertIn("Чистый PnL привязанных продаж +30 USDT · 1 из 1", result)
        self.assertIn("+6.00% от бюджета на старте", result)
        self.assertIn("Оценка открытого PnL +8 USDT · 1/1 поз.", result)
        self.assertIn("С меткой биржи 1, без метки биржи 0", result)
        self.assertIn("обязательств", result)
        self.assertNotIn("+455", result)
        self.assertNotIn("+800", result)

    def test_twelve_hour_report_labels_short_session_and_incomplete_reconciliation(self):
        sessions = SessionJournal(self.journal.connect)
        PositionOperations(self.ledger, sessions, "owner", {}, {}, self.journal.setup_current)
        self.trade("unsynced", [(110, "buy", 2, 100), (130, "sell", 1, 220)])
        result = session_window_report(self.ledger, "owner", session=self.session, as_of=270,
                                       marks={"unsynced": (245, Decimal(80))}, read_configured=True)
        self.assertIn("Сессия завершена раньше 12 часов", result)
        self.assertIn("Чистый PnL известных продаж +120 USDT", result)
        self.assertIn("Свежих оценок открытых позиций на границе окна 0/1", result)
        self.assertNotIn("цел", result)
        self.assertNotIn("+24.00%", result)
        self.assertIn("Общий открытый PnL неизвестен", result)

    def test_twelve_hour_report_migrates_legacy_marks_without_inventing_exchange_time(self):
        sessions = SessionJournal(self.journal.connect)
        self.trade("position", [(110, "buy", 2, 100)])
        with closing(self.journal.connect()) as db, db:
            db.execute("""CREATE TABLE session_window_marks (
                route TEXT NOT NULL, signal TEXT NOT NULL, observed_at REAL NOT NULL,
                quantity TEXT NOT NULL, proceeds TEXT NOT NULL, PRIMARY KEY(route,signal))""")
            db.execute("INSERT INTO session_window_marks VALUES('owner','position',197,'2','205')")
        ops = PositionOperations(self.ledger, sessions, "owner", {}, {}, self.journal.setup_current)
        result = ops.window_report(self.session, as_of=270)
        self.assertIn("Оценка открытого PnL +5 USDT · 1/1 поз.", result)
        self.assertIn("С меткой биржи 0, без метки биржи 1", result)

    def prepare_day(self, day: float | None = None) -> float:
        if day is None:
            day = moscow_day_start(1800000000)
        sessions = SessionJournal(self.journal.connect)
        PositionOperations(self.ledger, sessions, "owner", {}, {}, self.journal.setup_current)
        with closing(self.journal.connect()) as db, db:
            for venue, offset, budget in (("okx", -50, "500"), ("okx", 1, "100"),
                                          ("okx", 15, "300"), ("binance", 4, "999")):
                db.execute("""
                    INSERT INTO live_sessions(route,phase,budget,venue,started_at,ends_at)
                    VALUES('owner','ended',?,?,?,?)
                """, (budget, venue, day + offset, day + offset + 5))
            db.execute("INSERT INTO execution_sync VALUES('owner','okx','acct',?,?,1,1)",
                       (day + 30, day + 30))
        return day

    def test_day_counts_carryover_sales_after_fees_and_keeps_first_budget(self):
        day = self.prepare_day()
        self.trade("carry", [(day - 120, "buy", 3, 100), (day - 1, "sell", 1, 120),
                             (day, "sell", 1, 108), (day + 50, "sell", 1, 500)])
        loss = Fill("100", "100", "buy", Decimal(1), Decimal(100), Decimal(-1), "USDT", day + 2)
        sale = Fill("101", "101", "sell", Decimal(1), Decimal(100), Decimal(-1), "USDT", day + 20)
        self.ledger.bind("owner", "loss", 2, "okx", "BTC/USDT", "acct", "buy", [loss])
        self.ledger.bind("owner", "loss", 2, "okx", "BTC/USDT", "acct", "sell", [sale])
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE signal_order_links SET reconciled=1")
        result = daily_target_report(self.ledger, "owner", venue="okx", as_of=day + 30, read_configured=True)
        self.assertIn("Дневной бюджет первой сессии 100 USDT", result)
        self.assertNotIn("Пороги", result)
        self.assertIn("Чистый итог привязанных продаж +6 USDT", result)
        self.assertIn("+6.00% от дневного бюджета", result)
        self.assertNotIn("осталось", result)
        self.assertEqual(
            verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 30),
            (Decimal(100), Decimal(6)),
        )

    def test_day_reports_partial_and_final_sales_without_thresholds(self):
        day = self.prepare_day()
        self.trade("targets", [(day + 2, "buy", 2, 100), (day + 4, "sell", 1, 115),
                               (day + 24, "sell", 1, 105)])
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE signal_order_links SET reconciled=1")
            db.execute("UPDATE execution_sync SET checked_at=?, last_success=?", (day + 6, day + 6))

        first = daily_target_report(self.ledger, "owner", venue="okx", as_of=day + 8, read_configured=True)
        self.assertIn("+15.00% от дневного бюджета", first)
        self.assertNotIn("Порог", first)
        self.assertNotIn("осталось", first)
        self.assertEqual(
            verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 8),
            (Decimal(100), Decimal(15)),
        )

        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE execution_sync SET checked_at=?, last_success=?", (day + 25, day + 25))
        second = daily_target_report(self.ledger, "owner", venue="okx", as_of=day + 30, read_configured=True)
        self.assertIn("+20.00% от дневного бюджета", second)
        self.assertNotIn("Порог", second)
        self.assertNotIn("достигнут", second)
        self.assertEqual(
            verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 30),
            (Decimal(100), Decimal(20)),
        )

    def test_day_marks_missing_fees_stale_sync_and_foreign_quote_as_partial(self):
        day = self.prepare_day()
        self.trade("known", [(day - 10, "buy", 1, 100), (day + 4, "sell", 1, 120)])
        self.trade("fee", [(day - 8, "buy", 1, 100), (day + 5, "sell", 1, 120)], other_fee=True)
        for fill in (Fill("100", "100", "buy", Decimal(1), Decimal(100), Decimal(0), "", day + 2),
                     Fill("101", "101", "sell", Decimal(1), Decimal(104), Decimal(0), "", day + 20)):
            self.ledger.bind("owner", "eur", 2, "okx", "BTC/EUR", "acct", fill.side, [fill])
        result = daily_target_report(self.ledger, "owner", venue="okx", as_of=day + 150, read_configured=True)
        self.assertIn("Чистый итог известных продаж +20 USDT", result)
        self.assertIn("Без оценки комиссий", result)
        self.assertIsNone(verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 150))
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE signal_order_links SET reconciled=1")
            db.execute("UPDATE execution_sync SET checked_at=?, last_success=?", (day + 149, day + 149))
        self.assertIsNone(verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 150))
        self.assertIn("В других валютах", result)
        self.assertIn("Сверка исполнений неполная или устарела", result)
        self.assertNotIn("достигнут", result)
        self.assertNotIn("осталось", result)

    def test_day_without_linked_sales_distinguishes_missing_read_from_zero_result(self):
        day = self.prepare_day()
        result = daily_target_report(self.ledger, "owner", venue="okx", as_of=day + 30, read_configured=False)
        self.assertIn("Привязанных продаж за сегодня пока нет", result)
        self.assertIsNone(verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 30))
        self.assertIn("Подключи Read", result)
        self.assertNotIn("0.00%", result)

    def test_legacy_idle_sync_cannot_confirm_profit_or_goal(self):
        day = self.prepare_week()
        self.trade("new", [(day + 4, "buy", 1, 100), (day + 5, "sell", 1, 110)])
        self.reconcile(day + 9)
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE execution_sync SET matched=0,total=0")
        self.assertIsNone(verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 10))
        self.assertIsNone(self.verified_week(day + 10))
        self.assertIn("неполная или устарела", self.weekly(day + 10))

    def test_day_waits_for_reconciliation_after_most_recent_sale(self):
        day = self.prepare_day()
        self.trade("new", [(day + 4, "buy", 1, 100), (day + 33, "sell", 1, 110)])
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE signal_order_links SET reconciled=1")
        result = daily_target_report(self.ledger, "owner", venue="okx", as_of=day + 34, read_configured=True)
        self.assertIn("Чистый итог известных продаж +10 USDT", result)
        self.assertIsNone(verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 34))
        self.assertIn("Сверка исполнений неполная или устарела", result)
        self.assertNotIn("достигнут", result)
        self.assertNotIn("осталось", result)

    def test_verified_daily_profit_observes_pending_sale_in_its_caller_transaction(self):
        day = self.prepare_day()
        self.trade("sold", [(day + 2, "buy", 1, 100), (day + 4, "sell", 1, 120)])
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE signal_order_links SET reconciled=1")
            self.assertEqual(
                verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 30, db=db),
                (Decimal(100), Decimal(20)),
            )
            db.execute("INSERT INTO unlinked_sales VALUES('owner','okx','acct','ETH/USDT','pending','pending')")
            self.assertIsNone(verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 30, db=db))
            db.rollback()

        self.assertIsNone(verified_daily_profit(self.ledger, "owner", venue="okx", as_of=day + 200))

    def test_day_reports_current_profit_without_goal_after_later_loss_or_stale_sync(self):
        day = self.prepare_day()
        self.trade("profit", [(day + 1, "buy", 1, 100), (day + 10, "sell", 1, 120)])
        self.trade("loss", [(day + 2, "buy", 1, 100), (day + 25, "sell", 1, 95)])
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE signal_order_links SET reconciled=1")

        report = daily_target_report(self.ledger, "owner", venue="okx", as_of=day + 30, read_configured=True)
        self.assertIn("+15.00% от дневного бюджета", report)
        self.assertNotIn("цель", report)

        stale = daily_target_report(self.ledger, "owner", venue="okx", as_of=day + 200, read_configured=True)
        self.assertIn("Сверка исполнений неполная или устарела", stale)
        self.assertNotIn("цель", stale)
        self.assertNotIn("ориентир", stale)

        tomorrow = daily_target_report(self.ledger, "owner", venue="okx", as_of=day + 86400, read_configured=True)
        self.assertNotIn("цель", tomorrow)

    def prepare_week(self):
        return self.prepare_day(datetime.fromisoformat("2026-12-14T00:00:00+03:00").timestamp())

    def reconcile(self, at):
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE signal_order_links SET reconciled=1")
            db.execute("UPDATE execution_sync SET checked_at=?, last_success=?", (at, at))

    def weekly(self, at, *, read=True):
        return weekly_target_report(self.ledger, "owner", venue="okx", as_of=at, read_configured=read)

    def verified_week(self, at, **options):
        return verified_weekly_profit(self.ledger, "owner", venue="okx", as_of=at, **options)

    def test_week_uses_first_budget_and_net_sales_across_days_then_resets_monday_msk(self):
        monday = self.prepare_week()
        tuesday = monday + 86400
        self.trade("old", [(monday - 10, "buy", 1, 100), (monday - 1, "sell", 1, 500)])
        self.trade("profit", [(monday + 2, "buy", 1, 100), (monday + 4, "sell", 1, 115)])
        with closing(self.journal.connect()) as db, db:
            db.execute("""INSERT INTO live_sessions(route,phase,budget,venue,started_at,ends_at)
                          VALUES('owner','ended','200','okx',?,?)""", (tuesday, tuesday + 30))
        for fill in (Fill("100", "100", "buy", Decimal(1), Decimal(100), Decimal(-1), "USDT", tuesday + 2),
                     Fill("101", "101", "sell", Decimal(1), Decimal(97), Decimal(-1), "USDT", tuesday + 20)):
            self.ledger.bind("owner", "loss", 5, "okx", "BTC/USDT", "acct", fill.side, [fill])
        cutoff = monday + 7 * 86400
        self.reconcile(cutoff - 1)
        self.assertEqual(self.verified_week(cutoff - 1), (Decimal(100), Decimal(10)))
        result = self.weekly(cutoff - 1)
        self.assertIn("Неделя с 14.12.2026", result)
        self.assertIn("закрытым", result)
        self.assertIn("кошелька", result)
        self.assertIn("пополнений", result)
        self.assertIn("обязательств", result)
        self.assertIn("+10.00% от бюджета", result)
        self.assertIn("Недельная цель +5% достигнута", result)
        self.assertIsNone(self.verified_week(cutoff))
        self.assertIn("Неделя с 21.12.2026", self.weekly(cutoff))
        self.assertNotIn("достигнута", self.weekly(cutoff))

    def test_week_withholds_confirmation_for_open_positions_even_without_sales(self):
        week = self.prepare_week()
        self.trade("profit", [(week + 2, "buy", 1, 100), (week + 5, "sell", 1, 110)])
        self.trade("open", [(week + 7, "buy", 2, 100), (week + 20, "sell", 1, 103),
                            (week + 40, "sell", 1, 85)])
        for delta in (10, 30):
            self.reconcile(week + delta)
            self.assertIsNone(self.verified_week(week + delta))
            result = self.weekly(week + delta)
            self.assertIn("Открытых позиций 1", result)
            self.assertNotIn("достигнута", result)
            self.assertNotIn("+10.00%", result)
        self.reconcile(week + 45)
        self.assertEqual(self.verified_week(week + 45), (Decimal(100), Decimal(-2)))
        self.assertIn("До цели осталось 7 USDT", self.weekly(week + 45))

    def test_week_prices_all_open_inventory_from_depth_without_certifying_estimated_returns(self):
        week = self.prepare_week()
        self.trade("profit", [(week + 2, "buy", 1, 100), (week + 5, "sell", 1, 110)])
        self.trade("held", [(week - 7, "buy", 1, 80)])
        self.trade("open", [(week + 7, "buy", 2, 100), (week + 20, "sell", 1, 103)])
        at = week + 30
        self.reconcile(at)
        opened = self.ledger.get("owner", "open")
        held = self.ledger.get("owner", "held")
        assert opened is not None and held is not None
        with closing(self.journal.connect()) as db, db:
            record_depth_mark(db, "owner", opened, observed_at=at - 1,
                              source_at=at, proceeds=Decimal(102))
        partial = self.weekly(at)
        self.assertIn("Свежая глубина на весь остаток 1/2", partial)
        self.assertIn("неизвестны", partial)
        self.assertNotIn("≈102", partial)
        with closing(self.journal.connect()) as db, db:
            record_depth_mark(db, "owner", held, observed_at=at,
                              source_at=None, proceeds=Decimal(84))
        report = self.weekly(at)
        self.assertIn("С меткой биржи 1, только с временем запроса 1", report)
        self.assertIn("после комиссии ≈186 USDT", report)
        self.assertIn("от цены покупки ≈+6 USDT", report)
        self.assertNotIn("достигнута", report)
        self.assertIsNone(self.verified_week(at))
        self.assertIn("неизвестны", self.weekly(at + 6))

    def test_week_rejects_marks_before_the_last_fill_or_for_the_wrong_quantity(self):
        week = self.prepare_week()
        self.trade("open", [(week + 7, "buy", 2, 100), (week + 20, "sell", 1, 103)])
        opened = self.ledger.get("owner", "open")
        assert opened is not None
        with closing(self.journal.connect()) as db, db:
            record_depth_mark(db, "owner", opened, observed_at=week + 19,
                              source_at=None, proceeds=Decimal(103))
        self.assertIn("неизвестны", self.weekly(week + 21))
        with closing(self.journal.connect()) as db, db:
            db.execute("UPDATE position_depth_marks SET observed_at=?,quantity='2'", (week + 21,))
        self.assertIn("неизвестны", self.weekly(week + 21))

    def test_week_never_rounds_a_near_miss_up_to_the_target(self):
        week = self.prepare_week()
        self.trade("near", [(week + 2, "buy", 1, 100), (week + 3, "sell", 1, "104.99999999")])
        self.reconcile(week + 30)
        result = self.weekly(week + 30)
        self.assertIn("+4.99999999 USDT", result)
        self.assertIn("+4.99%", result)
        self.assertIn("До цели осталось 0.00000001 USDT", result)
        self.assertNotIn("достигнута", result)

    def test_week_requires_five_percent_net_after_fees(self):
        week = self.prepare_week()
        for fill in (Fill("10", "10", "buy", Decimal(1), Decimal(100), Decimal(0), "USDT", week + 2),
                     Fill("11", "11", "sell", Decimal(1), Decimal(105), Decimal("-0.001"), "USDT", week + 3)):
            self.ledger.bind("owner", "near", 1, "okx", "BTC/USDT", "acct", fill.side, [fill])
        self.reconcile(week + 30)
        self.assertEqual(self.verified_week(week + 30), (Decimal(100), Decimal("4.999")))
        result = self.weekly(week + 30)
        self.assertIn("+4.99% от бюджета", result)
        self.assertIn("До цели осталось 0.001 USDT", result)
        self.assertNotIn("достигнута", result)
        self.trade("rest", [(week + 31, "buy", 1, 100), (week + 32, "sell", 1, "100.001")])
        self.reconcile(week + 40)
        self.assertEqual(self.verified_week(week + 40), (Decimal(100), Decimal("5.000")))
        self.assertIn("Недельная цель +5% достигнута", self.weekly(week + 40))

    def test_week_rejects_estimated_foreign_fee_even_if_net_estimate_exceeds_target(self):
        week = self.prepare_week()
        self.trade("fee", [(week + 2, "buy", 1, 100), (week + 3, "sell", 1, 120)], other_fee=True)
        position = self.ledger.get("owner", "fee")
        assert position is not None
        rate = HistoricalRate("okx", "BNB", "USDT", Decimal(50), week,
                              (FxLeg("BNB/USDT", "BNB-USDT", False),))
        self.ledger.set_fee_rate("owner", position, "1", rate)
        self.reconcile(week + 30)
        self.assertIsNone(self.verified_week(week + 30))
        result = self.weekly(week + 30)
        self.assertIn("Продажи с оценкой комиссии ≈+15 USDT", result)
        self.assertNotIn("достигнута", result)

    def test_week_excludes_preweek_inventory_even_when_sale_is_at_monday_midnight(self):
        week = self.prepare_week()
        self.trade("carry", [(week - 4, "buy", 1, 100), (week, "sell", 1, 220)])
        self.trade("profit", [(week + 2, "buy", 1, 100), (week + 3, "sell", 1, 111)])
        self.reconcile(week + 30)
        result = self.weekly(week + 30)
        self.assertIn("прошл", result)
        self.assertNotIn("+131", result)
        self.assertNotIn("достигнута", result)
        self.assertIsNone(self.verified_week(week + 30))

    def test_week_needs_read_fresh_sync_and_reconciled_orders_even_after_recorded_target(self):
        week = self.prepare_week()
        self.trade("profit", [(week + 2, "buy", 1, 100), (week + 3, "sell", 1, 111)])
        self.assertIsNone(self.verified_week(week + 30))
        self.reconcile(week + 30)
        with closing(self.journal.connect()) as db, db:
            db.execute("INSERT INTO live_weekly_targets VALUES('owner','okx',?,10,?)", (week, week + 30))
            self.assertEqual(self.verified_week(week + 31, db=db), (Decimal(100), Decimal(11)))
            db.execute("INSERT INTO unlinked_sales VALUES('owner','okx','acct','ETH/USDT','pending','pending')")
            self.assertIsNone(self.verified_week(week + 31, db=db))
            db.execute("DELETE FROM unlinked_sales")
        self.assertIsNone(self.verified_week(week + 200))
        self.assertNotIn("достигнута", self.weekly(week + 200))
        self.assertNotIn("достигнута", self.weekly(week + 31, read=False))
        self.trade("loss", [(week + 35, "buy", 1, 100), (week + 36, "sell", 1, 93)])
        self.reconcile(week + 40)
        self.assertIn("+4.00%", self.weekly(week + 40))
        self.assertIn("До цели осталось 1 USDT", self.weekly(week + 40))
        self.assertIn("была достигнута", self.weekly(week + 40))

    def test_pending_purchase_blocks_weekly_progress_in_the_same_transaction(self):
        week = self.prepare_week()
        self.trade("profit", [(week + 2, "buy", 1, 100), (week + 5, "sell", 1, 110)])
        self.reconcile(week + 30)
        with closing(self.journal.connect()) as db, db:
            db.execute("INSERT INTO unlinked_buys VALUES('owner','okx','acct','BTC/USDT','999','test','pending')")
            self.assertIsNone(self.verified_week(week + 30, db=db))
            db.execute("UPDATE unlinked_buys SET state='ignored'")
            self.assertEqual(self.verified_week(week + 30, db=db), (Decimal(100), Decimal(10)))

    def test_week_blocks_missing_fees_other_quotes_and_mixed_accounts(self):
        week = self.prepare_week()
        self.trade("profit", [(week + 2, "buy", 1, 100), (week + 4, "sell", 1, 110)])
        self.trade("fee", [(week + 3, "buy", 1, 100), (week + 5, "sell", 1, 110)], other_fee=True)
        self.reconcile(week + 30)
        self.assertIsNone(self.verified_week(week + 30))
        self.assertIn("Без оценки комиссий", self.weekly(week + 30))
        for symbol, account in (("BTC/EUR", "acct"), ("ETH/USDT", "other")):
            for fill in (Fill("100", "100", "buy", Decimal(1), Decimal(100), Decimal(0), "", week + 2),
                         Fill("101", "101", "sell", Decimal(1), Decimal(104), Decimal(0), "", week + 20)):
                self.ledger.bind("owner", symbol, 2, "okx", symbol, account, fill.side, [fill])
            self.reconcile(week + 30)
            self.assertIsNone(self.verified_week(week + 30))
            self.assertIn("В других валютах" if account == "acct" else "разным аккаунтам", self.weekly(week + 30))

import json
import unittest
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from live_account_risk import AccountRiskBook
from live_execution_ledger import ExecutionLedger, Fill
from live_fx import FxLeg, HistoricalRate
from live_position_report import position_statistics
from live_session import Session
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
             route="owner", status="active", published=None, quoted=None):
        payload = {"session_id": session, "published_at": published, "plan": {"quote_observed_at": quoted}}
        with closing(self.journal.connect()) as db, db:
            db.execute("""INSERT INTO live_setups(id,event_id,revision,source,venue,symbol,issued_at,
                expires_at,status,payload) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                       (signal, signal, "r", "official", venue, "BTC/USDT", issued, expires, status,
                        json.dumps(payload)))
            db.execute("""INSERT INTO telegram_deliveries(signal_id,route,state,next_attempt_at,sent_at)
                VALUES(?,?,?,?,?)""", (signal, route, state, issued, sent))

    def trade(self, signal, steps, *, other_fee=False):
        for index, (stamp, side, size, price) in enumerate(steps, 1):
            currency = "BNB" if other_fee and index == 1 else "USDT"
            fee = Decimal("-0.1") if currency == "BNB" else Decimal(0)
            identity = str(self.next_id)
            self.next_id += 1
            fill = Fill(identity, identity, side, Decimal(size), Decimal(price), fee, currency, stamp)
            self.ledger.bind("owner", signal, 1, "okx", "BTC/USDT", "acct", side, [fill])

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
        rendered = self.report(marks={"position": (269.0, Decimal(7))})
        self.assertIn("Карточек 6 · доставлено 4 · привязано 1", rendered)
        self.assertIn("Пропущено владельцем 1 · истекло без связи 1 · отменено 1", rendered)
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
        self.trade("timed", [(110, "buy", 1, 100)])
        result = self.report()
        self.assertIn("Медиана от публикации · до котировки 1.0 с (1) · до доставки 3.0 с (1) "
                      "· до покупки 11.0 с (1)", result)

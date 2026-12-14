import json
import sqlite3
import unittest
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from live_delivery import TelegramOutbox
from live_execution_ledger import ExecutionLedger, Fill, OrderState
from live_expectancy import read_live_expectancy

BASE = 1_800_000_000


class ExecutionExpectancyTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "execution.sqlite3"
        self.ledger = ExecutionLedger(self.connect)
        TelegramOutbox(self.connect)

    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def track(
        self, index, issued, *, sell_price=104, source="market_chart", venue="okx", strategy="trend_v1",
        route="owner", symbol="BTC/USDT", terminal=True, observed=None, sold=True, fee_currency="USDT",
    ):
        signal = f"card{index}"
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO live_setups(id,event_id,revision,source,venue,symbol,issued_at,expires_at,status,payload)
                VALUES(?,?,?,?,?,?,?,?,?,?)
            """, (signal, f"event{index}", "recorded", source, venue, symbol, issued, issued + 60, "expired",
                  json.dumps({"plan": {"strategy": strategy, "stop": 97, "tp1": 102, "tp2": 104}})))
            db.execute("""
                INSERT INTO telegram_deliveries(signal_id,route,state,next_attempt_at,sent_at)
                VALUES(?,?,?,?,?)
            """, (signal, route, "sent", issued, issued + 3))

        trades = [("buy", 100, issued + 10, True, issued + 13, "USDT")]
        if sold:
            trades.append(("sell", sell_price, issued + 23, terminal, observed or issued + 26, fee_currency))
        for sequence, (side, price, stamp, reconciled, observed_at, fee_asset) in enumerate(trades):
            identity = str(index * 10 + sequence)
            fill = Fill(identity, identity, side, Decimal(1), Decimal(price), Decimal("-0.10"), fee_asset, stamp)
            order = OrderState(identity, side, Decimal(0), reconciled, observed_at, Decimal(1))
            self.ledger.bind(route, signal, 1, venue, symbol, "account", side, (fill,), order_state=order)

    def test_isolates_cohorts_and_uses_actual_quote_fees(self):
        self.track(1, BASE)
        self.track(2, BASE, sell_price=97)
        self.track(3, BASE, source="fed")
        self.track(4, BASE, strategy="different")
        self.track(5, BASE, symbol="ETH/USDT")
        self.track(6, BASE, venue="binance")
        self.track(7, BASE, route="another_route")
        result = read_live_expectancy(self.ledger, "owner", venue="okx", as_of=BASE + 30)

        key = ("BTC/USDT", "market_chart", "trend_v1")
        self.assertEqual(len(result), 4)
        self.assertEqual(result[key].executions, 2)
        self.assertEqual(result[key].event_count, 2)
        mean = result[key].mean_net_pct
        assert mean is not None
        self.assertAlmostEqual(mean, 0.3 / 100.1 * 100)
        self.assertIsNone(result[key].lower_net_pct)
        self.assertEqual(result[key].status, "unknown")
        self.assertEqual(result[key].sales_at_tp1, 1)
        self.assertEqual(result[key].sales_at_tp2, 1)
        self.assertEqual(result[key].sales_at_stop, 1)

    def test_excludes_future_confirmation_unreconciled_open_and_inexact_positions(self):
        self.track(1, BASE, observed=BASE + 50)
        self.track(2, BASE, terminal=False)
        self.track(3, BASE, sold=False)
        self.track(4, BASE, fee_currency="BNB")
        self.track(5, BASE - 100 * 86400)
        self.track(6, BASE + 100)
        key = ("BTC/USDT", "market_chart", "trend_v1")
        self.assertEqual(read_live_expectancy(self.ledger, "owner", venue="okx", as_of=BASE + 50), {})
        result = read_live_expectancy(self.ledger, "owner", venue="okx", as_of=BASE + 51)
        self.assertEqual(result[key].executions, 1)

    def test_lower_screen_requires_sample_and_days_and_can_be_negative(self):
        for i in range(20):
            self.track(i + 1, BASE + i * 86400, sell_price=104)
            self.track(i + 30, BASE + i * 86400, sell_price=97, source="fed")
            self.track(i + 60, BASE + i * 60, sell_price=104, source="bls")
        result = read_live_expectancy(self.ledger, "owner", venue="okx", as_of=BASE + 20 * 86400)
        supported = result[("BTC/USDT", "market_chart", "trend_v1")]
        weak = result[("BTC/USDT", "fed", "trend_v1")]
        small = result[("BTC/USDT", "bls", "trend_v1")]
        self.assertEqual(supported.status, "supported")
        assert supported.lower_net_pct is not None and supported.mean_net_pct is not None
        self.assertAlmostEqual(supported.lower_net_pct, supported.mean_net_pct)
        self.assertEqual(weak.status, "weak")
        assert weak.lower_net_pct is not None
        self.assertLess(weak.lower_net_pct, 0)
        self.assertEqual(small.status, "unknown")
        self.assertIsNone(small.lower_net_pct)

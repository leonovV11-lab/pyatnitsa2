import sqlite3
import unittest
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from live_account_risk import (
    AccountRiskBook,
    AccountScope,
    RiskUsage,
    common_shock,
    envelope,
)
from market import MarketError


class AccountRiskTests(unittest.TestCase):
    def test_realized_losses_and_carryover_consume_risk_without_borrowing_from_new_budget(self):
        result = envelope(
            Decimal(100), Decimal(60), Decimal(4), Decimal(1), Decimal(10),
            RiskUsage(Decimal(20), Decimal(1), Decimal(2), Decimal(5)),
        )
        self.assertEqual(result, (Decimal(20), Decimal("1.5")))
        with self.assertRaises(MarketError):
            envelope(
                Decimal(100), Decimal(60), Decimal(2), Decimal(1), Decimal(2),
                RiskUsage(Decimal(20), Decimal(1), Decimal(2), Decimal(5)),
            )

    def test_common_decline_shows_linked_cost_and_same_asset_concentration(self):
        used = RiskUsage(committed_usdt=Decimal(80),
                         committed_by_base=(("BTC", Decimal(45)), ("ETH", Decimal(20)), ("SOL", Decimal(15))))
        self.assertEqual(common_shock(used, "SOL", Decimal(20)),
                         (Decimal(100), Decimal(5), [("BTC", Decimal(45)), ("SOL", Decimal(35)), ("ETH", Decimal(20))]))

    def test_daily_limit_is_fixed_per_verified_account_and_moscow_day(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "risk.sqlite3"
            def connect():
                db = sqlite3.connect(path)
                db.row_factory = sqlite3.Row
                return db

            book = AccountRiskBook(connect)
            scope = AccountScope("owner", "okx", "account")
            with closing(connect()) as db, db:
                first = book.daily_limit(db, scope, 1_796_013_000, Decimal(100))
                same = book.daily_limit(db, scope, 1_796_013_001, Decimal(1000))
                next_day = book.daily_limit(db, scope, 1_796_099_400, Decimal(1000))
                isolated = book.daily_limit(db, AccountScope("owner", "binance", "account"),
                                            1_796_013_000, Decimal(1000))
            self.assertEqual(first, same)
            self.assertGreater(next_day, same)
            self.assertEqual(next_day, isolated)

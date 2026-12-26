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
    def test_common_decline_and_stops_use_independent_daily_limits_in_native_quote(self):
        # After realised losses, 1 USDT remains. At 5% that permits 20 USDT
        # in total. The separate stop budget leaves 0.4 USDT.
        used = RiskUsage(Decimal(15), Decimal("0.4"), Decimal("0.2"), Decimal("0.5"))
        available, risk = envelope(Decimal(100), Decimal(400), Decimal(0), Decimal(2),
                                   Decimal("1.5"), used, base="ETH")
        self.assertEqual((available, risk), (Decimal(10), Decimal("0.8")))
        total, loss, _ = common_shock(used, "ETH", available / 2)
        self.assertEqual((total, loss), (Decimal(20), Decimal(1)))

    def test_common_decline_blocks_new_risk_even_if_stop_cost_is_small(self):
        for already_committed in ("30", "31"):
            with self.subTest(commitment=already_committed), self.assertRaisesRegex(MarketError, "5%"):
                envelope(Decimal(100), Decimal(100), Decimal(0), Decimal(1), Decimal("1.5"),
                         RiskUsage(committed_usdt=Decimal(already_committed), open_risk_usdt=Decimal("0.01")))

    def test_stop_limit_still_applies_to_a_small_portfolio(self):
        with self.assertRaisesRegex(MarketError, "дневной"):
            envelope(Decimal(100), Decimal(100), Decimal(0), Decimal(1), Decimal("1.5"),
                     RiskUsage(Decimal(10), Decimal(1), Decimal("0.25"), Decimal("0.25")))

    def test_wallet_residuals_and_non_usdt_buy_funding_are_each_counted_once(self):
        # 10 USDT of linked BTC and a pending 2-USDT purchase funded with 4 EUR.
        prior = RiskUsage(committed_usdt=Decimal(12), committed_by_base=(("BTC", Decimal(10)), ("ETH", Decimal(2))),
                          committed_by_quote=(("EUR", Decimal(4)),))
        usage = prior.with_trading_wallet(
            base="ADA", quote="EUR",
            holdings={"USDT": Decimal(100), "BTC": Decimal("0.1"), "ETH": Decimal("0.3"),
                      "EUR": Decimal(20), "SOL": Decimal(5)},
            linked={"BTC": Decimal("0.1")},
            ask_usdt={"BTC": Decimal(100), "ETH": Decimal(20), "EUR": Decimal("0.5")},
        )
        self.assertEqual(usage.committed_usdt, Decimal(26))
        self.assertEqual(usage.wallet.funding_usdt, Decimal(8))
        self.assertEqual((usage.wallet.assets, usage.wallet.unpriced), (4, 1))
        self.assertIn("Общий риск счёта неизвестен", usage.wallet.describe())
        self.assertNotIn("SOL", usage.wallet.describe())
        available, _ = envelope(Decimal(100), Decimal(20), Decimal(4), Decimal(2), Decimal("1.5"), usage,
                                base="ADA")
        self.assertEqual(available, Decimal(16))
        total, loss, largest = common_shock(usage, "ADA", available / 2)
        self.assertEqual((total, loss), (Decimal(26), Decimal("1.3")))
        self.assertEqual(largest, [("BTC", Decimal(10)), ("ADA", Decimal(8)), ("ETH", Decimal(8))])

    def test_unknown_and_invalid_prices_are_not_counted_as_zero_cost_assets(self):
        used = RiskUsage().with_trading_wallet(
            base="BTC", quote="USDT", holdings={"SOL": Decimal(1), "XRP": Decimal(3), "ADA": Decimal(2)},
            linked={}, ask_usdt={"XRP": Decimal("NaN"), "ADA": Decimal(0)},
        )
        self.assertEqual((used.wallet.assets, used.wallet.unpriced), (3, 3))
        self.assertIn("0/3", used.wallet.describe())
        self.assertIn("Общий риск счёта неизвестен", used.wallet.describe())
        self.assertFalse(used.committed_by_base)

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

    def test_account_envelope_rejects_nonfinite_balances_and_invalid_risk_or_rates(self):
        for balance, rate, loss in (("Infinity", "1", "0"), ("NaN", "1", "0"), ("100", "0", "0"),
                                    ("100", "1", "-0.1")):
            with self.subTest(balance=balance, rate=rate, loss=loss), self.assertRaises(MarketError):
                envelope(Decimal(100), Decimal(balance), Decimal(1), Decimal(rate), Decimal(10),
                         RiskUsage(realized_losses_usdt=Decimal(loss)))

    def test_common_decline_groups_the_same_asset_held_in_different_pairs(self):
        used = RiskUsage(committed_usdt=Decimal(40),
                         committed_by_base=(("BTC", Decimal(25)), ("BTC", Decimal(15))))
        self.assertEqual(common_shock(used, "BTC", Decimal(10)),
                         (Decimal(50), Decimal("2.50"), [("BTC", Decimal(50))]))

    def test_one_asset_or_event_shares_a_single_allocation_across_quotes(self):
        used = RiskUsage(committed_usdt=Decimal(30),
                         committed_by_base=(("BTC", Decimal(6)), ("BTC", Decimal(8)), ("ETH", Decimal(16))),
                         committed_for_event=Decimal(15))
        args = (Decimal(100), Decimal(300), Decimal(0), Decimal(2), Decimal(10), used)
        self.assertEqual(envelope(*args, base="BTC")[0], Decimal(10))
        self.assertEqual(envelope(*args, base="ETH")[0], Decimal(8))
        self.assertEqual(envelope(*args, base="SOL")[0], Decimal(10))
        exhausted = RiskUsage(committed_usdt=Decimal(20), committed_by_base=(("BTC", Decimal(20)),))
        with self.assertRaisesRegex(MarketError, "BTC"):
            envelope(*args[:-1], exhausted, base="BTC")

    def test_incomplete_concentration_data_cannot_increase_the_allowance(self):
        for invalid in (Decimal(-1), Decimal("NaN"), Decimal("Infinity")):
            with self.subTest(invalid=invalid), self.assertRaises(MarketError):
                envelope(Decimal(100), Decimal(100), Decimal(0), Decimal(1), Decimal(10),
                         RiskUsage(committed_by_base=(("BTC", invalid),)), base="BTC")

    def test_wallet_only_adds_units_not_already_in_the_ledger(self):
        used = RiskUsage(committed_usdt=Decimal(15), committed_by_base=(("BTC", Decimal(15)),))
        linked = Decimal("0.1")
        exact = used.with_wallet_base("BTC", held=linked, linked=linked, ask_usdt=Decimal(100))
        self.assertEqual(exact, used)
        more = used.with_wallet_base("BTC", held=Decimal("0.12"), linked=linked, ask_usdt=Decimal(100))
        self.assertEqual(more.unlinked_base_cost, Decimal(2))
        self.assertEqual(common_shock(more, "BTC", Decimal(3)),
                         (Decimal(20), Decimal(1), [("BTC", Decimal(20))]))
        with self.assertRaisesRegex(MarketError, "сверка"):
            used.with_wallet_base("BTC", held=Decimal("0.09"), linked=linked, ask_usdt=Decimal(100))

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

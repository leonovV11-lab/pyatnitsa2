import unittest

import numpy as np

from research_launch_day_book import Book, coverage, forecast_columns, next_block
from research_launch_day_features import context
from research_launch_day_input import add
from research_launch_day_model import POLICIES, Forecast
from research_launch_day_trade import BASE, execution, settle

NAMES = tuple(f"COIN{i:02d}USDT" for i in range(20))


def example(q=1.0):
    x = np.ones((288, len(NAMES), 9))
    x[:, :, 4:6] = 20000
    x[:, :, 7:] = 10000
    p = context(252, NAMES, x)
    a = x[:36].copy()
    a[-6:, :, :4] = q
    a[-6:, :, 5] *= q
    return p, a, execution(a, p.prices, BASE)


class Wallet(unittest.TestCase):
    def test_one_account_with_many_trades(self):
        p, a, b = example(1.09)
        book = Book("adjusted", p.tick)
        reserve = p.offers(book.cash)
        r = settle(b, reserve)
        sel = np.arange(9)
        report = book.advance(p, b, r, sel, a, 0)
        self.assertEqual(report["bought"], 9)
        self.assertEqual(len(book.orders), 9)
        self.assertEqual(len(book.fills), 18)
        self.assertAlmostEqual(book.cash, 1000 + r.pnl[:9].sum())
        self.assertAlmostEqual(book.equity[-1], book.cash)
        self.assertEqual(len(book.equity), 37)
        self.assertLessEqual(book.cash / 1000 - 1, coverage(p, b)["upper"] + 1e-12)
        self.assertRaises(ValueError, book.advance, p, b, r, sel, a, 0)

    def test_budget_checks_and_capped_exit(self):
        p, a, b = example()
        a[30:, :, 4:6] = 1
        b = execution(a, p.prices, BASE)
        r = settle(b, p.offers(1000))
        for sel in [[0, 0], [20], [-1], list(range(10))]:
            self.assertRaises(
                ValueError, Book("raw", p.tick).advance, p, b, r, np.array(sel), a, 0
            )
        book = Book("raw", p.tick)
        book.advance(p, b, r, np.array([0]), a, 31)
        self.assertEqual(book.fills[-1]["side"], "writeoff")
        self.assertEqual(book.orders[0]["row"], 31)
        self.assertLess(book.cash, 901)
        self.assertGreater(book.cash, 900)

    def test_partial_when_only_one_lot_was_lost(self):
        funds = np.ones((288, 1, 9))
        funds[:, :, :4] = 1000
        funds[:, :, 4] = 1.672505
        funds[:, :, 5] = 1672.505
        funds[:-12, 0, 4:6] *= 2
        p = context(252, ("BTCUSDT",), funds)
        a = funds[:36].copy()
        a[1, 0, 4] = 1.999999
        a[1, 0, 5] = 1999.999
        z = execution(a, p.prices, BASE)
        r = settle(z, p.offers(1000))
        self.assertAlmostEqual(r.units[0], 0.01999999)
        b = Book("adjusted", 252)
        b.advance(p, z, r, np.array([0]), a, 0)
        self.assertEqual(b.orders[0]["partial"], 1)

    def test_stress_uses_own_eligible_bars(self):
        p, a, _ = example(1.10)
        a[0, :, 3] = 1.006
        x = add(p, a)
        x["names"] = np.array(NAMES)
        x["id"] = np.arange(20)
        x["offset"] = np.array([0, 20])
        x["meta"] = x["meta"][None, :]
        books = {k: Book(k, p.tick) for k in POLICIES}

        class Fixed:
            def predict(self, s, offer):
                value = s.features[:, 0] + 0.03
                return Forecast(
                    value, value, value, value, value, value, np.zeros((len(offer), 3))
                )

        _, report, _ = next_block(x, 0, p, Fixed(), books, 0)
        self.assertEqual(report["upper"], 0.0)
        self.assertGreater(report["stress_upper"], 0.05)
        self.assertGreater(books["stress"].cash, 1000.0)

    def test_no_outcome_in_current_selection(self):
        got = []
        for level in (1.9, 0.1):
            p, a, _ = example(level)
            x = add(p, a)
            x["names"] = np.array(NAMES)
            x["id"] = np.arange(20)
            x["offset"] = np.array([0, 20])
            x["meta"] = x["meta"][None, :]
            accounts = {k: Book(k, p.tick) for k in POLICIES}

            class Fixed:
                def predict(self, s, offer):
                    value = s.features[:, 0] + 0.03
                    return Forecast(
                        value,
                        value,
                        value,
                        value,
                        value,
                        value,
                        np.zeros((len(offer), 3)),
                    )

            e, summary, rows = next_block(x, 0, p, Fixed(), accounts, 0)
            got.append((e, summary, rows, accounts))
        for k in POLICIES:
            self.assertEqual(
                [q["row"] for q in got[0][3][k].orders],
                [q["row"] for q in got[1][3][k].orders],
            )
        self.assertNotAlmostEqual(
            got[0][3]["adjusted"].cash, got[1][3]["adjusted"].cash
        )
        for name in forecast_columns:
            np.testing.assert_array_equal(got[0][2][name], got[1][2][name])

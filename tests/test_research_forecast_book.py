import unittest

import numpy as np
from test_research_forecast_model import NAMES, make_panel

from research_forecast_book import portfolio, targets
from research_forecast_data import FIRST, VENUES, Panel


class Wallet(unittest.TestCase):
    def setUp(self):
        self.panels = {}
        for v in VENUES:
            p = make_panel(venue=v).section(FIRST, 4)
            x = p.x.copy()
            x[:, :, :6] = 10
            x[:, :, 7] = 10
            self.panels[v] = Panel(v, FIRST, NAMES, x)
        self.orders = [{(v, n) for v, n in zip(VENUES, NAMES)} for _ in range(4)]

    def test_single_wallet_costs_and_idle(self):
        self.orders[2] = set()
        planned = targets(self.panels, self.orders, 2)
        book = portfolio(self.panels, planned, "base")
        self.assertEqual(book["summary"]["initial"], 1000)
        self.assertEqual(book["summary"]["idle"], 1)
        self.assertEqual(book["summary"]["trades"], 12)
        self.assertLess(book["summary"]["end"], 1000)
        self.assertAlmostEqual(book["summary"]["net"], -book["summary"]["cost"])
        self.assertEqual(portfolio(self.panels, planned, "raw")["summary"]["end"], 1000)
        self.assertAlmostEqual(sum(book["venues"].values()), book["summary"]["end"])
        self.assertAlmostEqual(
            book["weeks"][0]["end_nav"], book["weeks"][1]["start_nav"]
        )
        self.assertLessEqual(book["weeks"][0]["debit"], 500)

    def test_single_asset_gain_is_weighted(self):
        p = self.panels["binance"]
        x = p.x.copy()
        x[-22, 0, 0] = x[-22, 0, 3] = 12
        self.panels["binance"] = Panel("binance", FIRST, NAMES, x)
        z = targets(self.panels, [{("binance", "ADA")}, set(), set(), set()], 2)
        book = portfolio(self.panels, z, "raw")
        self.assertAlmostEqual(book["weeks"][0]["ratio"], 0.025)
        self.assertEqual(book["summary"]["hits"], 0)

    def test_missing_and_unfillable(self):
        p = self.panels["binance"]
        x = p.x.copy()
        x[-28, 0, 1] = np.nan
        x[-15, 0, 0] = np.nan
        self.panels["binance"] = Panel("binance", FIRST, NAMES, x)
        z = targets(self.panels, self.orders, 2)
        book = portfolio(self.panels, z, "base")
        self.assertEqual(book["weeks"][0]["missed"], 1)
        self.assertEqual(book["weeks"][1]["lost"], 1)
        self.assertFalse(book["weeks"][1]["hit"])
        self.assertEqual(book["summary"]["trades"], 15)

    def test_bad_weights_or_duplicate(self):
        planned = targets(self.panels, self.orders, 2)
        planned["binance"][0] = 1
        with self.assertRaises(ValueError):
            portfolio(self.panels, planned, "base")
        self.orders[0].add(("okx", "ADA"))
        with self.assertRaises(ValueError):
            targets(self.panels, self.orders, 2)

    def test_partial_calendar_rejected(self):
        self.panels["okx"] = self.panels["okx"].section(FIRST, 3)
        with self.assertRaises(ValueError):
            targets(self.panels, self.orders, 2)

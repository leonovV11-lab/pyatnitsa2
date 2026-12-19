"""Directional controls and time isolation for a funding predictor on the spot market."""

from __future__ import annotations

import unittest
from dataclasses import replace
from decimal import Decimal

import numpy as np

from research_breadth_cash import Ledger
from research_breadth_data import BUY, HISTORY, WEEK, C, Frame, Q, midnight, reserved
from research_breadth_model import HORIZONS
from research_breadth_search import GRID, Portfolio, Rule
from research_funding_signals import (
    GATES,
    METHODS,
    conditions,
    decode,
    describe,
    orders,
    spot,
)


def tape():
    names = (
        "BTC",
        "ETH",
        "CAT",
        "DOG",
        "ABC",
        "YYY",
        "ZZZ",
        "SOL",
        "DOT",
        "LTC",
        "ETC",
        "BNB",
    )
    x = np.full((HISTORY + WEEK, len(names), 10), 100.0)
    x[:, :, 5] = 140
    x[:, :, 6] = 60
    x[:, :, Q] = 1_000_000
    x[:, :, BUY] = 600_000
    x[HISTORY - 1, :, C] = np.arange(len(names)) + 100
    rates = np.full((WEEK, len(names), 4), np.nan)
    rates[:, :, 0] = -np.arange(1, len(names) + 1) * 0.0005
    rates[:, :, 1] = -0.003
    rates[:, :, 2] = -0.0001
    return Frame(midnight("2020-01-06"), names, x), rates


class ConfirmedRate(unittest.TestCase):
    def setUp(self):
        self.p, self.r = tape()
        self.s = spot(self.p, 0)

    def test_decision_is_made_before_execution_or_later_rates(self):
        before = orders(self.s, self.r)
        x = self.p.x.copy()
        x[HISTORY:, :, C] = 74
        x[HISTORY:, :, BUY] = 1
        self.r[1:, :, 0] = 0.5
        after = orders(spot(replace(self.p, x=x), 0), self.r)
        for h in HORIZONS:
            np.testing.assert_array_equal(before.orders[h][0], after.orders[h][0])
        self.assertTrue(before.valid[0].all())
        self.assertFalse(after.valid[1:].any())
        self.assertEqual(before.regimes, after.regimes)

    def test_no_mark_backfill_or_substitution_by_symbol(self):
        self.r[0, 0, 3] = 49
        self.r[0, 1, 3] = 202
        self.r[0, 2, 3] = 205
        self.r[0, 3, :] = np.nan
        z = orders(self.s, self.r)
        self.assertEqual(z.valid[0, :5].tolist(), [False, True, False, False, True])
        self.assertTrue(orders(self.s, self.r, "spot").valid[0].all())
        self.assertTrue(np.all(orders(self.s, self.r, "opposite").orders[3][0] == 0))
        self.assertEqual(z.orders[3][0, 0, 0].tolist(), [12, 11, 10, 9])
        self.assertEqual(z.orders[3][0, 3, 0].tolist(), [2, 5, 6, 7])
        self.assertTrue(np.isfinite(self.r[0, 0, 0]))
        with self.assertRaises(ValueError):
            orders(self.s, self.r[:5])
        with self.assertRaises(ValueError):
            orders(self.s, self.r, "simulated_bonus")

    def test_filter_boundaries_and_negative_requirement(self):
        today = np.array([[0, -0.0003, -0.001, -0.003, -0.0031, 0.001]])
        mean = np.zeros_like(today)
        gate = conditions(today, mean)[0]
        self.assertEqual(gate.sum(axis=1).tolist(), [4, 3, 2, 1, 3])
        self.assertFalse(gate[:, 0].any())
        self.assertFalse(gate[:, 5].any())
        self.assertEqual(len(GATES), 5)
        self.assertEqual(len(METHODS), 8)

    def test_exclusion_from_picks_and_cross_sectional_feature(self):
        p, r = self.p, self.r
        mask = np.array([reserved(n) for n in p.names])
        self.assertTrue(mask.any())
        a = orders(spot(p, 0, "core"), r)
        b = orders(spot(p, 0, "reserved"), r)
        self.assertFalse(a.valid[:, mask].any())
        self.assertFalse(b.valid[:, ~mask].any())
        x = p.x.copy()
        x[:, mask, C] = 75
        x[HISTORY - 1, mask, C] = 80
        r[:, mask, 0] = -0.92
        check = orders(spot(replace(p, x=x), 0, "core"), r)
        self.assertEqual(a.regimes, check.regimes)
        for h in HORIZONS:
            np.testing.assert_array_equal(a.orders[h], check.orders[h])
        with self.assertRaises(ValueError):
            spot(p, 1)
        with self.assertRaises(ValueError):
            spot(p, 0, "test")

    def test_spot_history_flow_liquidity_and_price_confirmation(self):
        x = self.p.x.copy()
        x[HISTORY - 28, 0] = np.nan
        x[HISTORY - 1, 1, Q] = 299999
        x[HISTORY - 1, 1, BUY] = 299998
        x[HISTORY - 1, 2, BUY] = 499999
        x[HISTORY - 1, 3, C] = 99
        x[HISTORY - 1, 4, C] = 116
        x[HISTORY - 1, 5, BUY] = 500000
        x[HISTORY - 1, 5, C] = 115
        s = spot(replace(self.p, x=x), 0)
        self.assertEqual(s.valid[0, :6].tolist(), [False] * 5 + [True])
        self.assertTrue(s.valid[1, 0])

    def test_exact_fifteen_percent_edge_uses_decimal_string(self):
        x = self.p.x.copy()
        x[HISTORY - 2, :2, C] = 0.03
        x[HISTORY - 2, :2, 6] = 0.025
        x[HISTORY - 1, :2, C] = [0.0345, 0.03450000000000001]
        x[HISTORY - 1, :2, 6] = 0.025
        s = spot(replace(self.p, x=x), 0)
        self.assertEqual(s.valid[0, :2].tolist(), [True, False])

    def test_controlled_orders_value_spot_only(self):
        z = orders(self.s, self.r)
        rule = Rule(12, 0, 0, 1)
        b = Ledger(Portfolio("single", (rule.code,)), "base", initial=Decimal(1000))
        b.append(self.p, 0, z)
        out = b.finish()
        self.assertEqual(len(out["trades"]), 1)
        self.assertLess(out["summary"]["total"], 0)
        t = out["trades"][0]
        self.assertEqual(t["gross"], 0)
        self.assertGreater(t["cost"], 0)
        self.assertEqual(t["net"], -t["cost"])
        self.assertEqual(t["symbol"], self.p.names[-1])

    def test_all_codes_decode_only_with_the_correct_label(self):
        for i in range(GRID):
            b = Portfolio("single", (i,))
            d = describe(b)
            self.assertEqual(decode(d), b)
            self.assertIn(d["members"][0]["method"], METHODS)
            self.assertIn(d["members"][0]["gate"], GATES)
        with self.assertRaises(ValueError):
            decode(Portfolio("single", (0,)).describe())

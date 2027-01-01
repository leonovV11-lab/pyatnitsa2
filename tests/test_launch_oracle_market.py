import math
import unittest

import numpy as np

from research_launch_fixed_limits import quartile
from research_launch_oracle_market import build, levels


def raw():
    x = np.ones((576, 2, 6))
    x[:, :, 4:] = 3000.0
    return x


class MarketTest(unittest.TestCase):
    def test_alignment_and_caps(self):
        x = raw()
        x[289, 1, 4:] = [4000.0, 4004.0]
        x[291, 1, 4:] = [30000.0, 36000.0]
        m = build(x, [(0, 1)])
        self.assertAlmostEqual(m.price[0, 1], 1.001 * 1.0015)
        self.assertAlmostEqual(m.sale[3, 1], 1.2 * 0.998 * 0.9985)
        self.assertAlmostEqual(m.sold[3, 1], 300)
        self.assertAlmostEqual(m.buys("liquid")[0, 1], 40 * 1.001 * 1.0015)
        self.assertEqual(np.count_nonzero(m.buys("alerts")), 1)
        self.assertEqual(m.buys("hour")[0, 1], m.buys("liquid")[0, 1])
        self.assertEqual(m.buys("open")[284, 1], 30 * 1.0015)
        self.assertEqual(m.buys("open")[285, 1], 0)
        self.assertFalse(m.buys("liquid")[265:].any())
        with self.assertRaises(ValueError):
            m.buys("unplanned")

    def test_missing_cannot_create_liquidity(self):
        x = raw()
        x[100, 0] = np.nan
        x[288, 1] = np.nan
        m = build(x, [])
        self.assertGreater(m.buys("open")[0, 0], 10)
        self.assertEqual(m.buys("liquid")[0, 0], 0)
        self.assertEqual(m.buys("liquid")[0, 1], 0)
        self.assertEqual(m.sale[0, 1], 0)
        x[289, 0, 4:] = 0
        self.assertFalse(build(x, []).buys("open")[0, 0])

    def test_entry_on_both_sides_of_guard(self):
        for j in (288, 289):
            for price in (0.98, 1.008):
                x = raw()
                x[j, 0, :4] = price
                x[j, 0, 5] = price * x[j, 0, 4]
                m = build(x, [])
                self.assertGreater(m.buys("open")[0, 0], 10)
                self.assertEqual(m.buys("liquid")[0, 0] > 0, j == 289 and price < 1)
        x = raw()
        x[289, 0, 0] = 1.004
        self.assertEqual(build(x, []).buys("liquid")[0, 0], 0)

    def test_amount_conditions_and_alert_integrity(self):
        x = raw()
        x[289, 0, 4:] = 950
        m = build(x, [(0, 0)])
        self.assertEqual(m.buys("open")[0, 0], 0)
        self.assertEqual(m.buys("alerts")[0, 0], 0)
        for q in [[(0, 0), (0, 0)], [(1, 2)], [(265, 0)], [(-1, 1)]]:
            with self.assertRaises(ValueError):
                build(x, q)
        with self.assertRaises(ValueError):
            build(x[1:], [])

    def test_past_quartile(self):
        x = raw()
        x[:72, 1, 4:] = 100
        x[289, 1, 4:] = 200000
        m = build(x, [])
        self.assertEqual(m.buys("liquid")[0, 1], 12.0)
        self.assertGreater(m.buys("open")[0, 1], 1900)
        x[:, :, :] = np.random.default_rng(9001).uniform(30, 5000, size=x.shape)
        v = levels(x[:, :, 5])
        for j in (0, 1, 12, 100, 287):
            for i in range(2):
                q = x[j : 288 + j, i, 5]
                self.assertAlmostEqual(
                    v[j, i], 0.01 * min(quartile(q), math.fsum(q[-12:])), places=9
                )

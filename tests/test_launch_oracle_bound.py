import unittest

import numpy as np

from research_launch_oracle_bound import bound, certify, weights
from research_launch_oracle_market import Market


def market(buys, sales):
    shape = (288, 2)
    a, cap, b, v = [np.zeros(shape) for _ in range(4)]
    for t, i, amt in buys:
        a[t, i] = 1
        cap[t, i] = amt
    for s, i, price, volume in sales:
        b[s, i] = price
        v[s, i] = volume
    return Market(a, a, b, v, cap, cap, cap)


class DualTest(unittest.TestCase):
    def test_no_trade(self):
        m = market([], [])
        upper, f, z = certify(m, "liquid")
        self.assertAlmostEqual(upper, 1000, 3)
        self.assertEqual(len(f), 289)
        self.assertTrue(np.all(f[:-1] >= f[1:]))
        self.assertEqual(f[-1], 1)
        self.assertFalse(z.any())

    def test_concurrent_budget_not_duplicated(self):
        m = market(
            [(0, 0, 5000), (0, 1, 7000)], [(3, 0, 1.04, 5000), (3, 1, 1.03, 7000)]
        )
        self.assertGreater(bound(m, "open", np.ones(289), np.zeros((288, 2))), 1400)
        f = weights(m, "open")
        self.assertAlmostEqual(f[0], 1.04)
        self.assertAlmostEqual(certify(m, "open")[0], 1040, 3)
        self.assertAlmostEqual(certify(m, "hour")[0], 1000, 3)

    def test_sequential_trades_compound_after_release(self):
        def example(t):
            return market(
                [(0, 0, 2000), (t, 1, 2000)], [(3, 0, 1.04, 4000), (7, 1, 1.04, 4000)]
            )

        self.assertAlmostEqual(weights(example(3), "open")[0], 1.04)
        self.assertAlmostEqual(weights(example(4), "open")[0], 1.04**2)
        self.assertGreaterEqual(certify(example(4), "open")[0], 1000 * 1.04**2)

    def test_price_shadow_for_tiny_sale(self):
        m = market([(0, 0, 1500)], [(3, 0, 1.25, 40)])
        upper, f, z = certify(m, "open")
        self.assertTrue(1010 <= upper < 1010.001)
        self.assertTrue(z[3, 0] > 0)
        self.assertEqual(upper, bound(m, "open", f, z))

    def test_sale_time_weights_and_price_caps(self):
        m = market([(1, 0, 100)], [(3, 0, 8, 1), (4, 0, 1.2, 100), (5, 0, 1.15, 100)])
        f = np.ones(289)
        f[:5] = 1.01
        self.assertAlmostEqual(bound(m, "open", f, np.zeros((288, 2))), 1029, 3)
        z = np.zeros((288, 2))
        z[4, 0] = 0.05
        self.assertAlmostEqual(bound(m, "open", f, z), 1030, 3)

    def test_invalid_certificates(self):
        m = market([], [])
        f = np.ones(289)
        z = np.zeros((288, 2))
        for index, value in ((5, 0.99), (10, 1.01), (100, float("nan")), (288, 1.01)):
            v = f.copy()
            v[index] = value
            with self.assertRaises(ValueError):
                bound(m, "open", v, z)
        z[1, 0] = -1
        with self.assertRaises(ValueError):
            bound(m, "open", f, z)

    def test_exact_target_not_excluded(self):
        m = market([(150, 1, 100)], [(153, 1, 1.5, 1000)])
        self.assertGreaterEqual(certify(m, "open")[0], 1050)

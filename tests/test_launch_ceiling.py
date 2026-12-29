import unittest

import numpy as np

from research_launch_ceiling import best_prefix, bounds, economics
from research_launch_paths import BUY, SELL


class PortfolioCeiling(unittest.TestCase):
    def test_buy_probability_has_a_conditional_denominator(self):
        from research_launch_ceiling import conditional_chance

        r = {"p_positive": "0.15", "p_win_if_filled": "0.6", "p_fill": "0.25"}
        self.assertEqual(conditional_chance(r), 0.6)
        self.assertIsNone(conditional_chance({"p_positive": "0.15"}))
        with self.assertRaises(ValueError):
            conditional_chance(dict(r, p_fill="0.5"))

    def test_optimal_amount_may_be_intermediate(self):
        p = np.array(
            [
                [100.0, 130.0, 50.0, 50.0, 50.0, 50.0],
                [75.0, 80.0, 80.0, 80.0, 80.0, 80.0],
            ]
        )
        c = np.full((2, 6), 0.5)
        got = best_prefix(np.array([100.0, 100.0]), np.array([3.0, 3.0]), p, c)
        np.testing.assert_allclose(got, [115 * SELL - 100 * BUY, 0.0])

    def test_future_inventory_cannot_fund_an_earlier_ticket(self):
        a = {
            "tick": np.array([0, 0, 0, 288]),
            "turnover": np.full(4, 1000000.0),
            "net": np.array([0.1, 0.1, 0.2, 0.1]),
            "entry": np.ones(4),
            "in_price": np.ones(4) * 100,
            "out_price": np.array([110.0, 110.0, 120.0, 110.0]),
        }
        d = bounds(a, None, 1000.0, np.full(4, 150.0), np.ones(4, bool))
        self.assertAlmostEqual(
            d, 30.0 + 0.1 * (1000.0 + 200.0 * (150 * SELL / (100 * BUY) - 1)) * 0.1
        )
        self.assertEqual(
            bounds(a, None, 1000.0, np.full(4, 150.0), np.zeros(4, bool)), 0.0
        )

    def test_partial_capacity_bound_dominates_all_discrete_sizes(self):
        rng = np.random.default_rng(4)
        p = rng.uniform(60.0, 160.0, (21, 6))
        c = rng.uniform(0.0, 0.5, (21, 6))
        upper = best_prefix(np.full(21, 100.0), np.ones(21), p, c)
        for size in np.arange(0, 101) / 100.0:
            cash = -size * 100 * BUY * np.ones(21)
            q = np.full(21, size)
            for i in range(6):
                used = np.minimum(q, np.floor(c[:, i] * 1e8) / 1e8)
                cash += used * p[:, i] * SELL
                q -= used
            self.assertTrue(np.all(cash <= upper + 1e-9))

    def test_mean_win_and_loss_are_weighted_by_allocated_cash(self):
        d = economics([{"cost": 100.0, "pnl": 10.0}, {"cost": 25.0, "pnl": -4.0}])
        self.assertAlmostEqual(d["weighted_net"], 6 / 125.0)
        self.assertAlmostEqual(d["break_even_share"], 0.16 / (0.16 + 0.1))
        self.assertAlmostEqual(d["capital_won_share"], 0.8)
        self.assertEqual(economics([])["break_even_share"], None)

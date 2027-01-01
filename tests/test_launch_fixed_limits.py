"""The fixed-day opportunity frontier must never select an actual trade."""

import unittest

import numpy as np

import research_launch_fixed_limits as limits
from research_launch_universe_cash import V27, acquire, dispose


def bar(price, volume=5000.0):
    return np.array([price] * 4 + [volume, volume * price], float)


class TestLimits(unittest.TestCase):
    def test_rank_includes_idle_hours_and_only_complete_history(self):
        q = np.repeat(np.arange(24, dtype=float)[::-1], 12)
        self.assertEqual(limits.quartile(q), 60.0)
        q[-60:] = 0
        self.assertEqual(limits.quartile(q), 60.0)
        q[-72:] = 0
        self.assertEqual(limits.quartile(q), 0.0)
        q[1] = np.nan
        for bad in (q, np.ones(287), np.ones(289), np.full(288, -1.0)):
            with self.assertRaises(ValueError):
                limits.quartile(bad)

    def test_only_quarter_policies_cap_the_hour(self):
        for p in limits.POLICIES:
            self.assertEqual(limits.screen(p, 0, 2000.0, 5000.0), (2000.0, ""))
            if p in ("depth", "ready"):
                self.assertEqual(limits.screen(p, 204, 5000.0, 1000.0), (1000.0, ""))
                self.assertEqual(limits.screen(p, 204, 5000.0, 999.0), (999.0, "small"))
            else:
                self.assertEqual(limits.screen(p, 204, 5000.0, 0.0), (5000.0, ""))
            self.assertEqual(limits.screen(p, 276, 5000.0, 0.0)[1], "late")
            self.assertEqual(
                limits.screen(p, 205, 5000.0, 4000.0)[1],
                "late" if p in ("window", "ready") else "",
            )
        with self.assertRaises(ValueError):
            limits.screen("other", 1, 1000.0, 1.0)

    def test_delay_both_ways_caps_and_greedy_fractional_sale(self):
        # Decision 0, guard bar 0, buy in bar 1, no fill in wait bar 2.
        # Sell one unit at 3, 2 at 2, then 6.98 at 1.5. Out of order on tape.
        x = np.stack(
            [
                bar(1),
                bar(1, 1000),
                bar(1000),
                bar(1.5),
                bar(2, 200),
                bar(3, 100),
                bar(0.97),
            ]
        )
        status, steps, upper, loose = limits.frontier(x, 1.0, 20000.0)
        self.assertEqual((status, steps), ("bought", 998000000))
        net = 0.9985 * 0.998
        cost = 1.0015 / 0.998
        expected = (3 + 2 * 2 + 6.98 * 1.5) * net - 9.98 * cost
        self.assertAlmostEqual(upper, expected * (1 + 1e-12) + 1e-8, places=9)
        self.assertAlmostEqual(
            loose, 9.98 * (3 * net - cost) * (1 + 1e-12) + 1e-8, places=9
        )

    def test_ignores_losses_preserves_fractional_rounding_and_sell_vwap(self):
        x = np.stack(
            [bar(1), bar(1), bar(2), bar(1), bar(2, 100.00000099), bar(0.01), bar(7, 0)]
        )
        x[4, 0] = 20  # even an optimistic sale here uses the 2 VWAP
        x[4, 1] = 20
        _, _, a, b = limits.frontier(x, 1, 5000.0)
        self.assertAlmostEqual(a, 2 * 0.9985 * 0.998 - 1.0015 / 0.998 + 1e-8, places=9)
        self.assertGreater(b, a)
        x[4] = bar(1.0)
        self.assertEqual(limits.frontier(x, 1, 5000.0)[2:], (1e-8, 1e-8))

    def test_rejected_and_insufficient_entries_cannot_earn(self):
        for a, b, code in [
            (bar(2), bar(1), "guard"),
            (bar(1), bar(2), "limit"),
            (bar(1), bar(1, 0), "absent"),
            (bar(1), bar(1, 999 / 1.01), "small"),
        ]:
            self.assertEqual(
                limits.frontier(np.stack([a, b, bar(1), bar(4)]), 1.0, 5000.0),
                (code, 0, 0.0, 0.0),
            )

    def test_feasible_partial_sales_cannot_exceed_bounds(self):
        rng = np.random.default_rng(194)
        for _ in range(30):
            x = np.stack(
                [
                    bar(1),
                    bar(1),
                    bar(5),
                    *[bar(*row) for row in rng.uniform([0.5, 2], [1.5, 3200], (12, 2))],
                ]
            )
            _, max_n, upper, loose = limits.frontier(x, 1.0, 5000.0)
            self.assertLessEqual(upper, loose)
            for budget in (11.0, 30.0, 50.0):
                offer = acquire(V27, 1.0, budget, x[0], x[1])
                balance = offer.cash
                n = offer.steps
                self.assertLessEqual(n, max_n)
                for i in rng.permutation(np.arange(3, len(x))):
                    if not n:
                        break
                    if x[i, 3] > 1:
                        f = dispose(V27, n, x[i])
                        n -= f.steps
                        balance += f.cash
                self.assertLessEqual(balance, upper)

import unittest

import numpy as np

from research_crossspot_signals import BUY, EPOCH, SELL
from research_crossspot_verify import execution, previous_cohort


class VerificationTests(unittest.TestCase):
    def test_verifier_rejects_better_price_and_stale_time(self):
        x = np.tile([100.0, 100.0, 100.0, 100.0, 2.0, 200.0, 3.0, 1.0, 100.0], (50, 1))
        x[9, 1] = 108.0
        x[11, 0] = 103.0
        p = {
            "stamp": EPOCH,
            "entry_at": EPOCH + 60,
            "exit_at": EPOCH + 11 * 60,
            "buy_mid": 100.0,
            "sell_mid": 100.0 * BUY * 1.004 / SELL,
            "exit": "target",
        }
        self.assertEqual(len(execution(p, x)), 10)
        with self.assertRaises(ValueError):
            execution({**p, "sell_mid": 103.0}, x)
        with self.assertRaises(ValueError):
            execution({**p, "exit_at": EPOCH + 10 * 60}, x)
        x[9, 2] = 90.0
        with self.assertRaises(ValueError):
            execution(p, x)

    def test_daily_weights_ignore_same_day_and_old_data(self):
        # Count, sum of returns, profitable trades, positive gross returns
        samples = {
            (1, 0): [1, 999.0, 1, 1],
            (2, 0): [5, 0.05, 5, 5],
            (29, 0): [1, -0.04, 0, 1],
            (29, 1): [100, 2.0, 100, 100],
            (30, 0): [1, 0.02, 1, 1],
        }
        v = previous_cohort(samples, 30, 0)
        self.assertEqual(v["count"], 6)
        self.assertEqual(v["days"], 2)
        self.assertAlmostEqual(v["p_win"], 0.5)
        self.assertAlmostEqual(v["p_up"], 1.0)
        self.assertAlmostEqual(v["mean"], -0.015)
        self.assertAlmostEqual(v["se"], 0.025)

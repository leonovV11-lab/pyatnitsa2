"""Historical snapshots can see ended bars only, before any fill is tested."""

import unittest

import numpy as np

from research_launch_adaptive_features import LOOKBACK, STEP
from research_launch_day_source import origin
from research_launch_resilience_observed import signals, snapshot


def scenario():
    a = np.tile([100.0, 101.0, 99.0, 100.0, 1000.0, 100000.0, 1.0], (LOOKBACK, 6, 1))
    a[-7, :, 3] = 90.0
    a[-1, :, 3] = [93.0, 96.0, 95.0, 95.0, 95.0, 99.0]
    a[-6:, -1, 5] = 90000.0
    return a


class Market(unittest.TestCase):
    def test_confirmed_partial_recovery_ranks_before_selection(self):
        a = scenario()
        names = ("A", "B", "BTC", "D", "E", "F")
        q, cut = snapshot(origin("2024-08-01"), names, a)
        self.assertEqual(
            (cut["passed"], cut["up"], cut["down"], cut["regime"]), (5, 6, 6, 1)
        )
        self.assertEqual(q["local_rank"].tolist(), [0, 0, 1, 2, 0, 0])
        self.assertEqual(q["group"].tolist(), [4, 4, 3, 3, 4, 5])
        self.assertAlmostEqual(
            q["strength"][2], np.sqrt(np.log(95 / 90) * np.log(100 / 95))
        )
        self.assertEqual(q["strength"][-1], 0.0)
        self.assertEqual(cut["local_ranked"], 2)
        self.assertNotIn("net", q)

    def test_exact_breadth_threshold_uses_eligible_only(self):
        a = scenario()
        a[-7, :2, 3] = 100.0
        _, c = signals(a, np.arange(6), 2)
        self.assertEqual((c["regime"], c["down"], c["up"]), (1, 4, 4))
        a[-7, 4, 3] = 100.0
        self.assertEqual(signals(a, np.arange(6), 2)[1]["regime"], 0)
        self.assertEqual(signals(a, np.array([2, 3, 5]), 2)[1]["regime"], 1)
        a[-7, 2, 3] = 99.0
        self.assertEqual(signals(a, np.array([0, 1, 5]), 2)[1]["regime"], 0)
        self.assertEqual(signals(a, np.array([], dtype=int), 2)[1]["regime"], 0)
        self.assertRaises(ValueError, signals, a[STEP:], np.arange(6), 2)
        self.assertRaises(ValueError, signals, a, np.array([1, 1]), 2)

    def test_no_complete_recovery_or_median_lookahead(self):
        a = scenario()
        a[-1, 3, 3] = 100.0
        a[-1, 2, 3] = 90.0
        a[-STEP * 48 : -STEP, 5, 5] = 50000.0
        data, c = signals(a, np.arange(6), 2)
        self.assertEqual(c["regime"], 0)
        self.assertEqual(data["strength"][2], 0)
        self.assertEqual(data["strength"][3], 0)
        self.assertGreater(data["strength"][5], 0)
        self.assertEqual(data["usual"][5], 300000.0)
        self.assertEqual(data["turnover"][5], 540000.0)

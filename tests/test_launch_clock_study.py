import unittest

import numpy as np

from research_launch_clock_study import plans, subset_quality, verify_comparator
from research_launch_payoff import combine
from research_launch_payoff_study import arrays


class Clocks(unittest.TestCase):
    def test_narrow_plan_cannot_pick_extra_hours(self):
        tick = np.array([0, 0, 48, 48, 288, 288, 576, 576])
        x = {
            "tick": tick,
            "asset": np.tile([1, 0], 4),
            "names": np.array(["A", "B"]),
            "turnover": np.full(len(tick), 100000.0),
        }
        p = combine(np.tile([0.9, 0.6, 0.1, 0.02], (len(tick), 1)))
        p[-2:] = combine(np.tile([0.9, 0.1, 0.01, 0.5], (2, 1)))
        a, small = plans(x, p)
        self.assertEqual(small, {0: [1, 0], 288: [5, 4]})
        self.assertEqual(a[0], {0: [1, 0], 48: [3, 2], 288: [5, 4]})
        self.assertNotIn(48, small)
        p[2:4, :] = 0.0
        self.assertEqual(plans(x, p)[1], small)
        x["tick"][2] = 9
        with self.assertRaises(ValueError):
            plans(x, p)

    def test_early_move_and_profitable_exit_are_separate_measures(self):
        y = np.array([-0.1, 0.04, 0.0])
        d = {"entry_cap": np.array([1.0, 1.0, 0.0]), "net": y}
        p = combine(np.tile([0.5, 0.5, 0.2, 0.1], (3, 1)))
        a = arrays(d, p, np.ones(3, bool), np.full(3, 25.0), y * 25)
        a["early"] = np.array([True, False, True])
        r = subset_quality(a, a["signal"])
        self.assertEqual(r["n"], 3)
        self.assertAlmostEqual(r["early_move"], 2 / 3)
        self.assertAlmostEqual(r["positive"], 1 / 3)
        self.assertAlmostEqual(r["settled_pnl"], -1.5)
        self.assertEqual(subset_quality(a, np.zeros(3, bool)), {"n": 0})

    def test_one_wrong_mark_is_not_an_identical_comparator(self):
        x = np.array([1000.0, 1001.0, 999.0])
        a = {"total": 999.0}
        verify_comparator(a, x, a, x)
        with self.assertRaises(ValueError):
            verify_comparator(a, x, {"total": 1000.0}, x)
        with self.assertRaises(AssertionError):
            verify_comparator(a, x, a, np.array([1000.0, 1000.0, 999.0]))

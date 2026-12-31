"""Model values only use settled events and measured forward prices."""

import unittest

import numpy as np

from research_launch_universe_features import AFTER, HOUR, START
from research_launch_universe_fit import admit, join, lesson, project


def data():
    t = np.arange(START - 529 * HOUR, START + HOUR, HOUR, dtype=np.int64)
    n = len(t)
    return {
        "tick": t,
        "group": np.full(n, 31, dtype=np.int8),
        "change": np.full(n, 0.01),
        "fill": np.ones(n),
        "net": np.full(n, 0.001),
    }


class LagTest(unittest.TestCase):
    def test_full_purge_and_no_access_to_selected_outcome(self):
        z = data()
        z["net"][0] = -1.0
        z["net"][-25:] = -1.0
        z["change"][-25:] = 500.0
        q = project(z, START, START + HOUR)
        self.assertEqual(q["history"].tolist(), [504])
        self.assertAlmostEqual(q["p_win"][0], 1.0)
        self.assertAlmostEqual(q["expected"][0], 0.001)
        self.assertAlmostEqual(q["median"][0], 0.01)
        self.assertTrue(admit(31, q["history"][0], q["expected"][0]))
        z["net"][-26] = -1.0
        self.assertLess(project(z, START, START + HOUR)["expected"][0], 0.0)

    def test_win_conditional_denominator_and_unknown_direction(self):
        z = data()
        z["group"][:] = 4
        z["group"][-1] = 31
        cold = project(z, START, START + HOUR)
        self.assertEqual(cold["history"][0], 0)
        self.assertTrue(np.isnan(cold["p_win"][0]))
        z["group"][-27:-25] = 31
        z["change"][-27:-25] = np.nan
        z["net"][-27] = z["fill"][-27] = 0
        q = project(z, START, START + HOUR)
        self.assertEqual(q["history"][0], 2)
        self.assertEqual(q["p_win"][0], 1)
        self.assertEqual(q["p_fill"][0], 0.5)
        self.assertTrue(np.isnan(q["p_up"][0]))
        self.assertFalse(admit(31, 2, 0.002))
        self.assertTrue(admit(31, 24, 0.001))
        self.assertFalse(admit(15, 54, 0.15))

    def test_lesson_waits_for_25_hours_and_does_not_assume_sale(self):
        a = np.tile([100.0, 100.0, 100.0, 100.0, 10000.0, 1000000.0], (AFTER, 1, 1))
        x = {
            "asset": np.array([0]),
            "price": np.array([100.0]),
            "limit": np.array([40.0]),
        }
        q = lesson(x, a)
        self.assertEqual(q["fill"][0], 1.0)
        self.assertTrue(-0.0071 < q["net"][0] < -0.0069)
        a[288 + 1 :] = np.nan
        q = lesson(x, a)
        self.assertAlmostEqual(q["net"][0], -1, places=6)
        a[0, 0, 3] = 95.0
        q = lesson(x, a)
        self.assertEqual((q["fill"][0], q["net"][0]), (0.0, 0.0))
        short = lesson(x, a[:-1])
        self.assertAlmostEqual(short["change"][0], 0.0)
        self.assertTrue(np.isnan(short["net"][0]))
        self.assertTrue(np.isnan(lesson(x, None)["change"][0]))

    def test_population_sort_is_strict_and_reused(self):
        z = data()
        z["tick"][-2], z["tick"][-3] = z["tick"][-3], z["tick"][-2]
        self.assertRaises(ValueError, project, z, START, START + HOUR)
        self.assertRaises(ValueError, join, [{"x": np.zeros(2)}, {"y": np.zeros(2)}])

import unittest

import numpy as np
from test_research_relay_cash import flat
from test_research_relay_data import fixture

from research_relay_grid import STRIDE, Choices, Rule
from research_relay_rotation import (
    Seats,
    allocate,
    ceiling,
    reserved,
    roll,
    rotation_scores,
)


class AdaptiveTest(unittest.TestCase):
    def test_completed_weeks_and_outliers_only(self):
        values = np.full((3, 60), 1.01)
        active = np.ones_like(values, bool)
        values[0, :52] = 1.0
        values[0, 51] = 10.0
        values[1, 35] = 0.0
        short, long, live = rotation_scores(values, values, active, 52)
        self.assertAlmostEqual(short[0], 0.0)
        self.assertAlmostEqual(long[0], 0.0)
        self.assertFalse(live[1])
        self.assertTrue(live[2])
        self.assertGreater(short[2], 0.0)
        values[:, 52:] = 0.0
        again = rotation_scores(values, values, active, 52)
        for a, b in zip((short, long, live), again, strict=True):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            rotation_scores(values, values, active, 51)

    def test_distinct_methods_and_unallocated_capital(self):
        choices = np.array([0, 1, 512, 1024, 1536])
        factors = np.array([1.01, 1.02, 1.03, 0.96, 1.01])[:, None] * np.ones((5, 54))
        active = np.ones_like(factors, bool)
        active[4, :] = False
        result = allocate(choices, factors, factors, active, 52, "defensive")
        self.assertEqual(result.selected, (512, 1))
        self.assertEqual(result.capacity, 4)
        one = allocate(choices, factors, factors, active, 52, "one")
        self.assertEqual(one, Seats((512,), 1))
        raw = allocate(choices, factors, factors, active, 52, "ranked")
        self.assertEqual(raw, Seats((512, 1, 1024), 4))
        with self.assertRaises(ValueError):
            allocate(choices, factors, factors, active, 52, "test")

    def test_cash_parts_and_week_boundaries(self):
        p = flat()
        code = Rule(30, 0, 0).code
        pos = Choices(np.full((1, 4, STRIDE), 3, np.uint8), np.ones((10, 4, STRIDE), bool), np.arange(1))
        row = roll([p], pos, [Seats((code,), 4), Seats((), 4)] * 2, 0, "base")
        self.assertEqual(len(row["trades"]), 2)
        self.assertEqual(row["summary"]["idle"], 2)
        self.assertLessEqual(row["trades"][0]["debit"], 250)
        self.assertGreater(row["summary"]["end"], 990.0)
        self.assertEqual([x["week"] for x in row["trades"]], [0, 2])
        self.assertEqual(row["weeks"][2]["end_nav"], row["daily"][20])
        self.assertEqual(row["weeks"][1]["net"], 0)

    def test_no_anchor_orders(self):
        z = reserved([fixture()], np.arange(0, 6000, 67))
        self.assertFalse(((z.picks == 1) | (z.picks == 2)).any())

    def test_clairvoyant_reference(self):
        v = np.array([[1.2, 0.9, 1.05], [1.1, 0.8, 1.01], [1.0, 1.02, 1.08], [1.0, 0.95, 1.1]])
        s = ceiling(v)
        self.assertEqual(s["one"], 2)
        self.assertEqual(s["four"], 2)
        self.assertGreaterEqual(s["minimum_one"], 0.0)

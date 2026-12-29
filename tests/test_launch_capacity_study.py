import unittest

import numpy as np

from research_launch_capacity_study import daily_labels, intent, reference_rows
from research_launch_panel import WEEK


class Intent(unittest.TestCase):
    def setUp(self):
        self.rows = {
            "names": np.array(["A", "B"]),
            "asset": np.array([0, 1, 0]),
            "tick": np.array([0, 0, 48]),
            "reference": np.full(3, 100.0),
            "turnover": np.full(3, 40000.0),
            "net": np.array([1.0, 0.4, -0.3]),
        }
        self.orders = [
            {
                "tick": WEEK,
                "asset": "B",
                "reference": 100.0,
                "turnover": 40000.0,
                "budget": 31.0,
            },
            {
                "tick": WEEK,
                "asset": "A",
                "reference": 100.0,
                "turnover": 40000.0,
                "budget": 40.0,
            },
        ]

    def test_freezes_order_size_membership_and_order(self):
        plan, bound = intent(self.rows, self.orders, 1)
        self.assertEqual(plan, {0: [1, 0]})
        np.testing.assert_array_equal(bound, [40.0, 31.0, 0.0])
        self.rows["net"][:] = np.nan
        self.assertEqual(intent(self.rows, self.orders, 1)[0], plan)

    def test_reject_unknown_or_duplicate_intent(self):
        with self.assertRaises(ValueError):
            intent(self.rows, self.orders * 2, 1)
        self.orders[1]["reference"] = 50.0
        with self.assertRaises(ValueError):
            intent(self.rows, self.orders, 1)

    def test_only_historical_queries_used_for_daily_leg(self):
        needed = reference_rows(self.orders)
        self.assertEqual(needed, [("B", WEEK, 300), ("A", WEEK, 300)])
        x = np.full((300, 9), 100.0)
        x[:, 5] = 10000.0
        out = daily_labels(self.orders, dict.fromkeys(needed, x), self.rows["names"], 1)
        np.testing.assert_array_equal(out["asset"], [1, 0])
        self.assertEqual(out["entry_cap"][0], 1.0)
        self.assertAlmostEqual(out["turnover"][1], 40000.0)
        self.assertEqual(out["due"][1], 290)
        self.assertEqual(len(daily_labels([], {}, self.rows["names"], 1)["tick"]), 0)

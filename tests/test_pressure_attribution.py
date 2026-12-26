import unittest

import numpy as np
import pandas as pd

from pressure_policy import DAY, WEEK, Entry
from research_pressure_attribution import (
    cost_split,
    first_revisit,
    relative_value,
    sequential_reference,
)


class AttributionTests(unittest.TestCase):
    def test_fixed_fills_not_rerun(self):
        rows = pd.DataFrame(
            {
                "gross": [10.0, 3.0, -4.0],
                "fees": [1.0, 2.0, 1.0],
                "impact": [2.0, 2.0, 1.0],
                "pnl": [7.0, -1.0, -6.0],
                "cost": [500.0] * 3,
            }
        )
        out = cost_split(rows)
        self.assertEqual(out["wins_gross"], 2)
        self.assertEqual(out["wins_net"], 1)
        self.assertEqual(out["flipped"], 1)
        self.assertEqual(out["pnl"], 0.0)
        rows.loc[0, "fees"] += 0.1
        self.assertRaises(ValueError, cost_split, rows)

    def test_adverse_move_cancels_before_revisit(self):
        plan = Entry(100.0, 98.0, 103.0, 106.0, 10000.0)
        a = np.array([[102.0, 102.0, 102.0, 102.0, 1.0, 102.0]] * 6)
        a[3, 0] = 100.0
        self.assertEqual(first_revisit(a, plan), 3)
        a[2, 2] = 97
        self.assertIsNone(first_revisit(a, plan))
        a[2, 4:] = 0
        self.assertEqual(first_revisit(a, plan), 3)

    def test_earlier_reference_does_not_leak_weekly_labels(self):
        d = 20 * WEEK
        data = pd.DataFrame(
            {
                "week": [d - WEEK, d - WEEK, d - WEEK, d, d],
                "matured": [d - DAY - 1, d - DAY, d + 1, d + 10, d + 11],
                "net": [1.0, -1.0, -1.0, -1.0, -1.0],
                "p_win": [0.3, 0.2, 0.7, 0.2, 0.7],
            }
        )
        out = sequential_reference(data)
        self.assertEqual(out["n"], 2)
        self.assertEqual(out["past_brier"], 1.0)

    def test_pairwise_score_is_compared_on_same_clock_only(self):
        frame = pd.DataFrame(
            {
                "asset": ["A", "B", "C", "A"],
                "stamp": [0, 0, 0, 1800],
                "net": [-0.01, 0.02, -0.04, 1.0],
                "adjusted": [0.2, 0.8, 0.8, 1.0],
                "pressure": [0.0, 0.1, 0.7, 0.9],
            }
        )
        out = relative_value(frame)
        self.assertEqual(out["clocks"], 1)
        self.assertAlmostEqual(out["best_minus_worst"], -0.03)

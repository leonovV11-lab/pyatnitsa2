import unittest

import numpy as np

from research_launch_opportunity import compare, hindsight
from research_launch_panel import WEEK


class Benchmark(unittest.TestCase):
    def test_excludes_misses_and_unavailable_bars(self):
        rows = {
            "tick": np.array([0, 0, 0, 0, 48, 48, 48, 48, WEEK - 48]),
            "asset": np.array([0, 1, 2, 3, 0, 1, 2, 3, 1]),
            "net": np.array([0.04, 0.03, 0.0, 0.5, -0.01, 0.0, 0.0, 0.0, 0.5]),
            "turnover": np.array(
                [
                    20000.0,
                    100000.0,
                    100000.0,
                    100000.0,
                    50000.0,
                    80000.0,
                    100000.0,
                    100000.0,
                    100000.0,
                ]
            ),
            "entry": np.array([1, 1, -1, 1, 1, 1, -1, -1, 1]),
            "eligible": np.array([1, 1, 1, 0, 1, 1, 1, 1, 1], bool),
        }
        self.assertEqual(hindsight(rows, "eligible", WEEK), {0: [1, 0]})
        self.assertEqual(hindsight(rows, "liquid", WEEK), {0: [3, 1, 0]})
        with self.assertRaises(ValueError):
            hindsight(rows, "full", WEEK)
        rows["net"][2] = 0.25
        with self.assertRaises(ValueError):
            hindsight(rows, "eligible", WEEK)

    def test_partial_slice_is_outside_weekly_counts(self):
        rows = [
            {"complete": False, "return": 0.5, "trades": 3},
            {"complete": True, "return": 0.04, "trades": 2},
            {"complete": True, "return": 0.05, "trades": 2},
        ]
        a = compare(rows)
        self.assertEqual(a["weeks"], 2)
        self.assertEqual(a["hits"], 1)
        self.assertEqual(a["max"], 0.05)

import tempfile
import unittest
from pathlib import Path

import numpy as np

import research_launch_panel as p


def bars(n=4):
    x = np.empty((p.LENGTH, n, 9))
    x[:] = [100, 100.2, 99.5, 100, 100, 10000, 100, 50, 5000]
    return x


class PanelTest(unittest.TestCase):
    def test_dates_are_contiguous_moscow_weeks(self):
        self.assertEqual(p.monday(-16), "2024-09-09")
        self.assertEqual(p.monday(0), "2024-12-30")
        self.assertEqual(p.monday(52), "2025-12-29")
        self.assertEqual(p.monday(100), "2026-11-30")
        self.assertEqual(p.stamp(0, 0), "2024-12-30T00:00+03:00")
        self.assertEqual(p.stamp(1, -1), "2025-01-05T23:55+03:00")

    def test_future_changes_outcomes_only(self):
        x = bars(5)
        x[:, :1, :] = np.nan
        x[p.WEEK - 1, 1, 3] = 100.9
        x[p.WEEK - 1, 1, 1] = 101.0
        a = p.build_week(x, np.arange(5), 6)
        self.assertEqual(a["coverage"].shape, (42, 6))
        np.testing.assert_array_equal(a["coverage"][0], [0, 4, 3, 3, 3, 0])
        x[p.WEEK + 24 : p.WEEK + 40, 2, 3] = 105.0
        x[p.WEEK + 24 : p.WEEK + 40, 2, 1] = 105.1
        b = p.build_week(x, np.arange(5), 6)
        rows = a["tick"] == 0
        for key in ("asset", "features", "eligible", "turnover", "reference"):
            np.testing.assert_array_equal(a[key][rows], b[key][rows])
        self.assertFalse(a["early"][rows].any())
        self.assertTrue(b["early"][rows].any())
        self.assertEqual(set(a["asset"][rows]), {1, 2, 3, 4})

    def test_boundary_truncation_and_empty_market(self):
        x = bars()
        x[:] = np.nan
        y = p.build_week(x, np.arange(4), 4)
        self.assertEqual(len(y["tick"]), 0)
        self.assertEqual(y["features"].shape, (0, len(p.COLUMNS)))
        self.assertFalse(y["coverage"].any())
        with self.assertRaises(ValueError):
            p.build_week(x[:-1], np.arange(4), 4)

    def test_frozen_file_checks_feature_order(self):
        x = bars()
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            data = p.build_week(x, np.arange(4), 4)
            p.save_week(dest, 4, ("A", "B", "C", "D"), np.arange(4), x, data)
            week = p.load_week(dest, 4)
            np.testing.assert_array_equal(week["features"], data["features"])
            self.assertEqual(tuple(week["names"]), ("A", "B", "C", "D"))
            self.assertEqual(p.mark_data(dest, 4)["marks"].shape, (p.WEEK, 4))
            with self.assertRaises(ValueError):
                p.save_week(
                    dest,
                    5,
                    ("A", "B", "C", "D"),
                    np.arange(4),
                    x,
                    {**data, "net": np.array([np.nan])},
                )

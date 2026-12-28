import unittest

import numpy as np

from research_launch_horizon import CUT, DAY, changes, horizon, relative
from research_launch_paths import GAP, LIMIT, LOST, OUTSIDE, STOP, TRAIL


def bars(t=0, n=2):
    x = np.ones((CUT - t + 9, n, 9))
    x[:, :, :4] = 100.0
    return x


class Horizon(unittest.TestCase):
    def test_archive_uses_symbols_not_the_pin_mapping(self):
        from pathlib import Path
        from unittest.mock import patch

        import research_launch_horizon as h

        class Archive:
            names = ("AAAUSDT", "ZZZUSDT")

            def __init__(self):
                self.members = {
                    "2024-09": (self.names, {"AAAUSDT": "a", "ZZZUSDT": "b"})
                }

            def _inventory(self, m):
                return self.members[m]

            def _month(self, m):
                return np.broadcast_to(np.arange(2.0)[None, :, None], (30 * 288, 2, 9))

        with patch.object(h, "Archive", return_value=Archive()):
            w, names, ids, x = next(h.slices(Path("."), -16, -15))
            self.assertEqual(w, -16)
            self.assertEqual(names, Archive.names)
            np.testing.assert_array_equal(ids, [0, 1])
            np.testing.assert_array_equal(x[-1, :, 0], [0.0, 1.0])

    def test_unchanged_exits_sunday_not_after_a_day(self):
        for t in range(0, 5 * DAY, DAY):
            for lag in (1, 3):
                x = bars(t)
                x[CUT - t + lag, 0, 0] = 110.0
                a = horizon(x, np.full(2, 100.0), lag)
                self.assertEqual(a["why"][0], LIMIT)
                np.testing.assert_array_equal(a["exit"] + t, CUT + lag)
                self.assertEqual(a["out_price"][0], 110.0)
                self.assertLess(a["net"][1], 0.0)

    def test_stop_trailing_and_prior_to_buy(self):
        x = bars()
        x[:3, :, 3] = 50.0
        x[6, 0, 3] = 97.5
        x[8, 0, 0] = 92.0
        x[5, 1, 3] = 104.0
        r = horizon(x, np.full(2, 100.0), 3)
        np.testing.assert_array_equal(r["why"], [STOP, LIMIT])
        self.assertEqual(r["exit"][0], 10)
        self.assertEqual(horizon(x, np.full(2, 100.0), 3, True)["why"][1], TRAIL)

    def test_missing_and_no_fabricated_fill(self):
        x = bars()
        x[1, 0, 0] = 101.0
        x[10, 1] = np.nan
        r = horizon(x, np.full(2, 100.0))
        np.testing.assert_array_equal(r["why"], [OUTSIDE, GAP])
        self.assertEqual(r["net"][0], 0.0)
        x[12:18, 1] = np.nan
        a = horizon(x, np.full(2, 100.0))
        self.assertEqual(a["why"][1], LOST)
        self.assertEqual(a["net"][1], -1.0)
        with self.assertRaises(ValueError):
            horizon(x[:-1], np.full(2, 100.0))

    def test_full_week_of_past_bars_only(self):
        x = np.full((2016, 3, 9), 2.0)
        x[-289, 0, 3] = 4.0
        x[-49, 0, 3] = 6.0
        a = changes(x)
        np.testing.assert_allclose(a[0], [1.0, 0.5, 1.0, 0.5])
        x[-48:] = 11.0
        np.testing.assert_array_equal(changes(x), a)
        with self.assertRaises(ValueError):
            changes(x[:-1])
        x[0, 0, 3] = np.nan
        with self.assertRaises(ValueError):
            changes(x)

    def test_untrimmed_outcomes_and_equal_times(self):
        tick = np.array([0, 0, 288])
        a, b = relative(tick, np.array([-1.0, 0.5, 0.15]))
        np.testing.assert_allclose(a, [-0.75, 0.75, 0.0])
        np.testing.assert_allclose(b, [0.5, 0.5, 1.0])

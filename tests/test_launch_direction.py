import unittest

import numpy as np

from research_launch_direction import change, guard, price


class Direction(unittest.TestCase):
    def test_interval_is_from_released_history_only(self):
        vol = np.arange(20.0)
        y = np.linspace(-0.2, 0.2, 20)
        p = price(vol, vol - 10, y, np.array([0.0, 1.0]), np.array([0.1, 0.2]))
        np.testing.assert_allclose(p[0, :3], np.quantile(y, [0.1, 0.5, 0.9]))
        self.assertEqual(p[0, 3], 0.5)
        with self.assertRaises(ValueError):
            price(vol, vol, y * np.nan, vol, vol)

    def test_skip_missing_instead_of_forward_fill(self):
        bars = np.ones((2016, 2))
        bars[100, 0] = np.nan
        bars[287] = 2.0
        bars[288] = 5.0
        out = change(
            np.array([0, 0]),
            np.array([1, 2]),
            np.ones(2),
            {"marks": bars, "ids": np.array([1, 2])},
        )
        self.assertTrue(np.isnan(out[0]))
        self.assertEqual(out[1], 1.0)

    def test_intraday_is_opt_in_and_uses_24h_not_midnight(self):
        from research_launch_clock import CLOCK

        ix = np.array([48])
        src = {"marks": np.arange(1.0, 2017.0)[:, None], "ids": np.array([0])}
        with self.assertRaises(ValueError):
            change(ix, np.array([0]), np.array([48.0]), src)
        result = change(ix, np.array([0]), np.array([48.0]), src, clock=CLOCK)
        self.assertAlmostEqual(float(result[0]), 336 / 48 - 1)

    def test_whole_previous_week_is_embargoed(self):
        self.assertEqual(guard(52, set(range(25, 51))), list(range(25, 51)))
        with self.assertRaises(ValueError):
            guard(52, set(range(25, 52)))

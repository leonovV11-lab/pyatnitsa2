import unittest

import numpy as np

from research_launch_position import clock, positioning


def sample():
    x = np.ones((600, 7))
    x[:, 0] = np.arange(600) * 300
    x[:, 1] = 100
    x[:, 2] = 5000
    return x


class Positioning(unittest.TestCase):
    def test_no_future_no_dollar_revaluation(self):
        x = sample()
        t = np.array([300 * 350])
        limit = 344
        x[limit, 1] = 125
        x[limit, 3:6] = [4, 3, 1]
        a = positioning(t, x)
        self.assertAlmostEqual(a[0, 0], np.log(1.25))
        self.assertAlmostEqual(a[0, 1], np.log(1.25))
        self.assertAlmostEqual(a[0, 2], 0.8)
        self.assertAlmostEqual(a[0, 3], 0.75)
        self.assertAlmostEqual(a[0, 4], 0.5)
        self.assertAlmostEqual(a[0, 5], 0.0)
        x[limit + 1 :, 1:] = 1e6
        x[:, 2] *= 2.0
        np.testing.assert_array_equal(a, positioning(t, x))
        np.testing.assert_array_equal(a, positioning(t, x[: limit + 1]))

    def test_staleness_and_gaps(self):
        x = sample()
        t = np.array([300 * 350])
        self.assertTrue(np.isnan(positioning(t, x[:341])).all())
        self.assertTrue(np.isnan(positioning(t, x[:342])[0, -1]))
        self.assertTrue(np.isfinite(positioning(t, x[:343])[0, -1]))
        x[344, 1] = np.nan
        self.assertTrue(np.isnan(positioning(t, x)[0, :2]).all())
        x[344, 5] = 0
        self.assertEqual(positioning(t, x)[0, 4], 0.0)
        np.testing.assert_array_equal(positioning(t, x[:0]), np.full((1, 6), np.nan))

    def test_strict_times(self):
        x = sample()
        t = np.array([300 * 350])
        for bad in (x[::-1], x[:, 1:], np.vstack((x, x[-1:]))):
            with self.assertRaises(ValueError):
                positioning(t, bad)
        with self.assertRaises(ValueError):
            positioning(np.repeat(t, 2), x)
        self.assertEqual(len(clock(103)), 36)
        self.assertEqual(len(clock(52)), 42)
        self.assertEqual(clock(103)[0] - clock(102)[-1], 4 * 3600)
        with self.assertRaises(ValueError):
            clock(104)

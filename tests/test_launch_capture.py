import unittest

import numpy as np

from research_launch_capacity import paths
from research_launch_clock import CLOCK
from research_launch_horizon import CUT
from research_launch_paths import BUY, LIMIT, OUTSIDE, SELL, STOP, TAKE


def candles(n=1):
    a = np.ones((CUT + 9, n, 9), float)
    a[:, :, :4] = 100
    a[:, :, 4] = 1000
    a[:, :, 5] = 100000
    return a


def run(a, capture=True):
    return paths(
        a,
        np.full(a.shape[1], 100.0),
        np.full(a.shape[1], 100.0),
        clock=CLOCK,
        capture=capture,
    )


class Capture(unittest.TestCase):
    def test_high_does_not_trigger_or_alter_control(self):
        a = candles()
        a[0, 0, 1] = 150
        a[12, 0, 1] = 178
        self.assertEqual(run(a)["why"][0], LIMIT)
        a[12, 0, 3] = 104
        self.assertEqual(run(a, False)["why"][0], LIMIT)
        new = run(a)
        self.assertEqual(new["why"][0], TAKE)
        self.assertEqual(new["due"][0], 14)
        self.assertLess(new["net"][0], 0)

    def test_closing_bar_cannot_be_sold_immediately(self):
        a = candles()
        a[1, 0, 3] = 104.0
        a[2, 0, 5] = 300000
        a[3, 0, 5] = 104000
        new = run(a)
        self.assertEqual(new["due"][0], 3)
        self.assertAlmostEqual(new["net"][0], 104 * SELL / (100 * BUY) - 1)

    def test_path_precedence_and_delay(self):
        a = candles(4)
        a[0, 0, 3] = 104
        a[1, 1, 3] = 97.5
        a[2, :, 3] = 104
        a[3, 2, 3] = 90
        a[1, 3, 5] = 101000
        out = run(a)
        np.testing.assert_array_equal(out["why"], [OUTSIDE, STOP, TAKE, LIMIT])
        self.assertEqual(out["net"][0], 0)
        self.assertEqual(out["due"][2], 4)
        self.assertEqual(out["entry_price"][3], 101.0)

    def test_cap_with_writeoff(self):
        a = candles()
        a[9, 0, 3] = 104.1
        a[11:17, 0, 4:6] = [10, 1050]
        out = run(a)
        np.testing.assert_allclose(out["sale_cap"], 0.1)
        self.assertAlmostEqual(out["unfilled"][0], 1 / BUY - 0.6)
        self.assertAlmostEqual(out["net"][0], 0.6 * 105 * SELL / 100 - 1)
        a[17, 0, 4:6] = [99999, 9999999]
        self.assertEqual(out["net"][0], run(a)["net"][0])

    def test_final_bar_trigger_same_money(self):
        a = candles()
        a[CUT - 1, 0, 3] = 111
        old, new = run(a, False), run(a)
        self.assertEqual(old["net"][0], new["net"][0])
        self.assertEqual(old["due"][0], new["due"][0])
        a[CUT - 2, 0, 3] = 103.99999
        self.assertEqual(run(a)["due"][0], old["due"][0])

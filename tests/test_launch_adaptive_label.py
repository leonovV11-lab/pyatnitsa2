import unittest
from decimal import Decimal as D

import numpy as np
from test_launch_adaptive_features import NAMES, frame, view

from research_launch_adaptive_features import LIFE, TIME_EXIT
from research_launch_adaptive_label import observe, trial
from research_launch_okx_fills import Grid

G = Grid(D("0.0001"), D("0.00001"), 1000)


def bar(p=1.0, v=100000.0):
    return [p, p, p, p, v, v * p, int(v > 0.0)]


def path():
    return np.tile(bar(), (LIFE, 1))


class Outcomes(unittest.TestCase):
    def test_exact_boundary_keeps_tick_above_out(self):
        for dist, threshold in ((0.015, 1.11305), (0.08, 1.0396)):
            for price, expected in (
                (threshold, 4),
                (threshold + 0.00001, TIME_EXIT),
                (threshold - 0.00001, 4),
            ):
                z = path()
                z[2] = bar(1.13)
                z[3] = bar(price)
                z[4:] = bar(1.13)
                self.assertEqual(trial(G, 1.0, dist, 100.0, z).trigger, expected)

    def test_trailing_exit_has_full_wait_and_does_not_see_later_high(self):
        z = path()
        z[4] = bar(1.1)
        z[5] = bar(1.03)
        z[6] = bar(1.5)
        z[7] = bar(1.02)
        z[8:] = bar(0.5)
        f = trial(G, 1.0, 0.05, 100.0, z)
        self.assertEqual((f.trigger, f.last, f.trailing), (6, 8, True))
        self.assertTrue(f.filled)
        self.assertGreater(f.net, 0.01)
        self.assertLess(f.net, 0.02)
        self.assertEqual(f.left, 0)
        z[8:] = bar(2.0)
        again = trial(G, 1.0, 0.05, 100.0, z)
        self.assertEqual(f, again)

    def test_no_trigger_for_idle_prices_partial_exit_and_time_limit(self):
        z = path()
        z[5] = bar(0.1, 0)
        z[TIME_EXIT:] = bar(1.0, 0)
        z[TIME_EXIT + 1] = bar(1.0, 1900.0)
        f = trial(G, 1.0, 0.015, 100.0, z)
        self.assertEqual(f.trigger, TIME_EXIT)
        self.assertFalse(f.trailing)
        self.assertGreater(f.left, 0)
        self.assertLess(f.net, -0.8)
        self.assertEqual(f.last, TIME_EXIT + 2)
        z[0] = bar(1.01)
        h = trial(G, 1.0, 0.015, 100.0, z)
        self.assertEqual(h.net, 0.0)
        self.assertFalse(h.filled)
        self.assertRaises(ValueError, trial, G, 1.0, 0.05, 100.0, z[:-1])

    def test_maturity_and_missing_candles_excluded(self):
        q = view(660, NAMES, frame())
        raw = np.tile(path()[:, None, :], (1, 3, 1))
        raw[3, 1] = np.nan
        raw[1, 0] = bar(1.2)
        obs = observe(q, (G,) * 3, raw, q.tick + LIFE)
        self.assertTrue(np.isnan(obs.net[1]))
        self.assertTrue(np.isnan(obs.change[1]))
        self.assertEqual(obs.net[0], 0)
        self.assertEqual(obs.fill[0], 0)
        self.assertLess(obs.net[2], 0.0)
        self.assertEqual(obs.fill[2], 1.0)
        self.assertRaises(ValueError, observe, q, (G,) * 3, raw, q.tick + LIFE - 1)

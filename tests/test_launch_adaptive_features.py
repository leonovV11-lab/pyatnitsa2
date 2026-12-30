import unittest

import numpy as np

from research_launch_adaptive_features import FACTORS, LOOKBACK, view

NAMES = ("AAA", "BTC", "V")


def frame():
    a = np.empty((LOOKBACK, 3, 7))
    a[:] = [1.0, 1.02, 0.98, 1.0, 10_000, 10_000, 1.0]
    return a


class Features(unittest.TestCase):
    def test_simultaneous_selection_from_past_only(self):
        z = frame()
        z[-1, 0, :6] = [1.1, 1.1, 1.1, 1.1, 10000, 11000]
        z[-1, 2] = [1.0, 1.0, 1.0, 1.0, 0, 0, 0]
        history = np.concatenate((z, frame()))
        q = view(660, NAMES, history[:LOOKBACK])
        self.assertEqual(q.ids.tolist(), [0, 1])
        self.assertEqual(q.seen, 3)
        self.assertAlmostEqual(q.breadth, 0.5)
        self.assertEqual(q.limit.tolist(), [121.0, 120.0])
        self.assertEqual(q.trail[1], 0.015)
        self.assertTrue(0.015 < q.trail[0] <= 0.08)
        self.assertEqual(q.x.shape, (2, len(FACTORS)))
        self.assertTrue(np.isfinite(q.x).all())
        history[LOOKBACK:] *= 7000
        np.testing.assert_array_equal(view(660, NAMES, history[:LOOKBACK]).x, q.x)
        self.assertRaises(ValueError, view, 660, NAMES, history)
        self.assertRaises(ValueError, view, 661, NAMES, z)

    def test_capacity_floor_and_gap(self):
        z = frame()
        z[-288:-12, 0, 4:6] = 200.0
        self.assertEqual(view(660, NAMES, z).ids.tolist(), [1, 2])
        z[-10, 2] = np.nan
        self.assertEqual(view(660, NAMES, z).ids.tolist(), [1])
        z[0, 1] = np.nan
        self.assertFalse(view(660, NAMES, z).ids.size)
        z = frame()
        z[-288:-12, 0, 4:6] = 1900.0
        v = view(660, NAMES, z)
        self.assertAlmostEqual(v.limit[0], 57.0)
        self.assertEqual(v.trail.shape, (3,))

    def test_prelisting_and_prior_only_btc_beta(self):
        z = frame()
        rng = np.random.default_rng(5)
        r = rng.normal(size=LOOKBACK) * 0.001
        px = np.exp(np.cumsum(r))
        for j in (0, 1):
            z[:, j, :4] = px[:, None]
            z[:, j, 5] = z[:, j, 4] * px
        z[2, 2] = np.nan
        q = view(660, NAMES, z)
        self.assertAlmostEqual(q.beta[0], 1.0)
        self.assertTrue(np.allclose(q.x[0, :3], 0.0))
        z[-72:, 0, :4] *= 1.05
        x = view(660, NAMES, z)
        self.assertAlmostEqual(x.beta[0], q.beta[0])
        self.assertGreater(x.x[0, 1], q.x[0, 1])
        self.assertEqual(len(x.ids), 2)

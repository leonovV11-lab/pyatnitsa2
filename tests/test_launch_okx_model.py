"""A forecast may query only matured, non-overlapping reference windows."""

import unittest
from dataclasses import replace

import numpy as np

from research_launch_okx_model import (
    N_ANALOG,
    PAST,
    Memory,
    Observation,
    features,
    forecast,
)
from research_launch_okx_source import START


def panel(count=175):
    z = np.ones((count, 12, 3, 7))
    z[:, :, :, :4] = 10.0
    z[:, :, :, 4] = 500.0
    z[:, :, :, 5] = 5000.0
    return z


def sample(t=START):
    return features(t, ("A", "BTC", "C"), panel())


def history(x):
    out = []
    for k in range(PAST, 0, -1):
        prior = replace(x, tick=x.tick - k * 72)
        out.append(
            Observation(
                prior,
                np.array([0.01, 0.02, 0.03]),
                np.array([0.1, 0.1, 0.1]),
                np.array([True, True, True]),
            )
        )
    return out


class Model(unittest.TestCase):
    def test_features_share_clock_skip_inactive_and_bad_history(self):
        p = panel()
        p[-1, -1, 2, 6] = 0
        p[-4, 4, 0] = np.nan
        r = features(START, ("A", "BTC", "C"), p)
        self.assertEqual(r.ids.tolist(), [1])
        self.assertTrue(np.isfinite(r.x).all())
        self.assertEqual(r.breadth, 0.0)
        self.assertRaises(ValueError, features, START, ("A", "BTC", "C"), p[:-1])
        self.assertRaises(ValueError, features, START + 1, ("A", "BTC", "C"), p)

    def test_btc_regression_uses_preceding_week_and_removes_identical_change(self):
        p = panel()
        p[:, :, :, :4] = (
            np.exp(np.sin(np.arange(175) * 0.2) * 0.02)[:, None, None, None] * 10
        )
        p[-6:, :, :, 0:4] *= 1.05
        y = features(START, ("A", "BTC", "C"), p)
        np.testing.assert_allclose(y.beta, 1.0, atol=1e-12)
        np.testing.assert_allclose(y.x[:, :2], 0.0, atol=1e-10)
        self.assertAlmostEqual(y.breadth, 1.0)

    def test_one_record_per_prior_time_and_no_future(self):
        q = sample()
        prior = history(q)
        f = forecast(q, prior)
        self.assertEqual(len(set(f.times[0])), N_ANALOG)
        self.assertTrue((f.times <= q.tick - 72).all())
        self.assertTrue((f.symbols == 0).all())
        self.assertTrue((f.up == 1.0).all())
        np.testing.assert_allclose(f.expected, 0.1)
        np.testing.assert_allclose(f.score, 0.05)
        self.assertEqual(f.order.tolist(), [0, 1, 2])
        self.assertRaises(
            ValueError, forecast, q, prior[:-1] + [replace(prior[-1], view=q)]
        )
        self.assertRaises(ValueError, forecast, q, [prior[-2]] * PAST)
        self.assertRaises(ValueError, forecast, q, prior[1:])

    def test_missing_outcomes_and_early_losses_not_silent_winners(self):
        q = sample()
        lost = history(q)
        for i, z in enumerate(lost):
            z.change[:] = np.nan
            z.net[:] = 0.04 if i >= PAST - 21 else -0.01
        f = forecast(q, lost)
        self.assertTrue(np.isnan(f.up).all())
        self.assertEqual(f.order.size, 0)
        self.assertGreater(f.score[0], 0.0)
        self.assertTrue(np.isnan(f.low).all())

    def test_inactive_subinterval_cannot_move_active_range(self):
        p = panel()
        p[-3, 1, 0, 6] = 0.0
        p[-3, 1, 0, 4:6] = 0.0
        p[-3, 1, 0, :4] = 20.0
        x = features(START, ("A", "BTC", "C"), p)
        self.assertAlmostEqual(x.x[0, 4], 0.0)

    def test_maturity_guard(self):
        q = sample()
        x = history(q)[0]
        m = Memory()
        self.assertRaises(ValueError, m.add, x, x.view.tick + 60)
        m.add(x, x.view.tick + 72)
        self.assertRaises(ValueError, m.add, x, x.view.tick + 72)
        self.assertRaises(ValueError, m.predict, q)

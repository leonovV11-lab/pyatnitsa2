"""Conditional outcome regression, separated cash risks and purged dates."""

import unittest
from dataclasses import replace
from itertools import pairwise

import numpy as np

from research_launch_adaptive_features import FACTORS, View
from research_launch_adaptive_fit import REFIT, split
from research_launch_adaptive_label import Observation
from research_launch_flow_fit import (
    Layer,
    Model,
    Sample,
    adjustments,
    coefficients,
    collect,
    estimate,
    fit,
)


def batch(n=8):
    return Sample(
        np.repeat(np.arange(3), n),
        np.zeros((3 * n, 2)),
        np.tile(
            np.array(
                [[0.02, 0.01, 1, 1, 1], [-0.01, -0.03, 0, 1, 0]]
                + [[0.0, 0.0, 0.0, 0.0, 0.0]] * (n - 2)
            ),
            (3, 1),
        ),
    )


def view():
    return View(
        tick=72,
        names=("AAA", "BTC", "ETH"),
        seen=3,
        price=np.ones(3),
        hour=np.ones(3),
        trail=np.ones(3) * 0.02,
        beta=np.ones(3),
        breadth=0.5,
        ids=np.arange(3),
        limit=np.asarray([20.0, 100.0, 400.0]),
        x=np.zeros((3, len(FACTORS))),
    )


def simple(a=0.01, b=0.02, fill=0.3, shift=0.0):
    w = np.zeros((2, 1 + len(FACTORS), 5))
    w[:, 0] = [[a, 0.01, 0.75, fill, 0.8], [b, 0.01, 0.75, fill, 0.8]]
    return Model(
        72,
        w,
        np.array([shift, 0.0, 0.0, 0.0, 0.0]),
        np.array([-0.2, 0.0, 0.2]),
        np.zeros((3, 3), int),
        np.array([0.5, 0.5, 0.5]),
    )


class Conditional(unittest.TestCase):
    def test_non_execution_does_not_dilute_the_conditional_estimate(self):
        a = coefficients(batch(4))
        b = coefficients(batch(20))
        self.assertAlmostEqual(a[0, 0], 0.005)
        self.assertAlmostEqual(b[0, 0], 0.005)
        self.assertAlmostEqual(b[0, 4], 0.5)
        self.assertAlmostEqual(a[0, 3], 0.5)
        self.assertAlmostEqual(b[0, 3], 0.1)
        s = batch(4)
        s.y[s.y[:, 0] < 0, 0] = -1.0
        self.assertAlmostEqual(coefficients(s)[0, 0], -0.49)

    def test_only_filled_leaders_enter_calibration_and_absence_abstains(self):
        b = batch(4)
        w = np.zeros((3, 5))
        w[1, 0] = 0.01
        b.x[::4, 0] = 1
        calibration = adjustments(b, w)
        assert calibration is not None
        a, q = calibration
        self.assertAlmostEqual(a[0], 0.01)
        self.assertTrue((np.diff(q) >= 0).all())
        b.x[2::4, 0] = 2
        self.assertIsNone(adjustments(b, w))

    def test_score_uses_lower_model_and_capped_cash(self):
        q = view()
        z = estimate(q, simple(), None)
        np.testing.assert_allclose(z["conditional"], 0.015)
        np.testing.assert_allclose(z["expected"], 0.0045)
        np.testing.assert_allclose(z["score"], [0.06, 0.3, 0.3])
        np.testing.assert_equal(z["rank"], [3, 1, 2])
        f = estimate(q, simple(a=-0.01, b=0.05), None)
        self.assertTrue((f["expected"] > 0).all())
        self.assertFalse(f["rank"].any())
        self.assertTrue(f["all_rank"].all())
        self.assertFalse(estimate(q, simple(fill=0), None)["rank"].any())
        self.assertFalse(estimate(q, simple(shift=-0.02), None)["rank"].any())
        for t in (72 - 6, 72 + REFIT):
            q = replace(q, tick=t)
            self.assertRaises(ValueError, estimate, q, simple(), None)

    def test_no_valid_signed_interval_disables_only_signed_arm(self):
        q = view()
        for z in [estimate(q, simple(), np.full(6, np.nan)), estimate(q, None, None)]:
            self.assertTrue(np.isnan(z["expected"]).all())
            self.assertFalse(z["all_rank"].any())
        self.assertRaises(ValueError, estimate, q, simple(), np.ones(6))
        self.assertTrue(estimate(q, simple(), None)["rank"].all())

    def test_training_does_not_admit_future_or_partial_labels(self):
        from research_launch_adaptive_features import LIFE

        n = 6 * 10000
        periods = split(n)
        for a, b in pairwise(periods):
            self.assertLess(a[-1] + LIFE, b[0])
        self.assertLess(periods[-1][-1] + LIFE, n)
        q = view()
        a = Observation(
            q=q,
            trigger=np.ones(3),
            last=np.ones(3),
            trailing=np.ones(3),
            left=np.zeros(3),
            paid_end=np.ones(3),
            net=np.array([-0.4, np.nan, 0.01]),
            fill=np.array([1.0, np.nan, 1.0]),
            change=np.array([-0.3, np.nan, 0.12]),
        )
        obs = {72: Layer(a, np.full(6, np.nan))}
        self.assertRaises(ValueError, collect, range(72, 84, 6), obs, False)
        b = collect(range(72, 78, 6), obs, False)
        assert b is not None
        np.testing.assert_allclose(b.y[:, 0], [-0.4, 0.01])
        self.assertIsNone(collect(range(72, 78, 6), obs, True))
        self.assertRaises(ValueError, fit, n, obs, True)

"""Causal split, conditional payout model and failure on altered dates."""

import unittest
from unittest.mock import patch

import numpy as np

from research_launch_adaptive_features import LIFE
from research_launch_barrier_fit import (
    Model,
    assess,
    fit,
    predict,
    reference,
    split,
)
from research_launch_day_source import DAY


def data(t):
    # The leader of each 20-asset slice includes one hit and one miss.
    tick = np.repeat(np.arange(t - 24 * DAY - LIFE, t + DAY, 6), 20)
    j = np.arange(len(tick)) % 20
    x = np.zeros((len(tick), 24))
    x[:, 0] = np.where(j == 0, 0.7, np.where(j == 1, 0.5, 0.1))
    buy = (j < 15).astype(float)
    hit = np.where(buy > 0, (j == 0).astype(float), np.nan)
    net = np.where(buy > 0, np.where(hit == 1, 0.04, -0.02), 0.0)
    return {"tick": tick, "x": x, "fill": buy, "event": hit, "net": net}


def fake(x, y, t):
    return 0.5 if np.mean(y) > 0.4 else "classifier"


def scores(h, x):
    return np.full(len(x), 0.5) if h == 0.5 else x[:, 0]


class TestFit(unittest.TestCase):
    def test_clock_uses_only_mature_data(self):
        d = 100 * DAY
        (a, b), (c, e) = split(d)
        self.assertEqual(
            (a, b, c, e),
            (d - 24 * DAY - LIFE, d - 5 * DAY, d - 4 * DAY - LIFE, d - LIFE),
        )
        self.assertEqual(c - b, LIFE)
        z = data(d)
        with (
            patch("research_launch_barrier_fit.learn", side_effect=fake),
            patch("research_launch_barrier_fit.predict", side_effect=scores),
        ):
            m = fit(z, d)
            self.assertIsNotNone(m)
            future = z["tick"] >= e
            z["net"][future] = 5.0
            z["fill"][future] = 0.0
            z["event"][future] = np.nan
            z["x"][future, 0] = 0.9
            n = fit(z, d)
            assert m and n
            np.testing.assert_allclose(m.cal, n.cal)
            self.assertEqual(m.counts, n.counts)
            self.assertAlmostEqual(m.cal[0], 0.25)
            self.assertAlmostEqual(m.cal[1], -0.1)
            np.testing.assert_allclose(m.cal[2:6], [0.04, -0.02, 1.0, 0.0])
            z["event"][z["fill"] == 1] = 0.0
            self.assertIsNone(fit(z, d))
            z["event"][:] = 0.0
            self.assertRaises(ValueError, fit, z, d)

    def test_hit_odds_weight_actual_payouts_not_the_raw_barrier(self):
        m = Model(
            0,
            0.6,
            0.6,
            np.array([0.0, 0.0, 0.03, -0.02, 0.7, 0.1]),
            np.array([0.5, 0.2, 0.3]),
            {},
        )
        x = np.zeros((2, 24))
        x[1, 23] = np.nan
        s = assess(m, x, np.array([40.0, 20.0]), 0)
        np.testing.assert_allclose(s["p_win"], 0.46)
        np.testing.assert_allclose(s["expected"], 0.006)
        np.testing.assert_allclose(s["score"], [0.24, 0.12])
        np.testing.assert_equal(s["rank"], [1, 2])
        self.assertRaises(ValueError, assess, m, x, np.ones(2), DAY)
        self.assertRaises(ValueError, assess, m, x, np.ones(2), -6)

    def test_unverified_tape_means_no_action_in_those_rows(self):
        x = np.zeros((3, 21))
        x[0, 14] = np.nan
        m = Model(
            0,
            0.7,
            0.8,
            np.array([0.0, 0.0, 0.03, -0.02, 0.7, 0.1]),
            np.array([0.5, 0.2, 0.3]),
            {},
        )
        y = assess(m, x, np.ones(3) * 100, 0)
        np.testing.assert_equal(y["all_rank"], [0, 1, 2])
        self.assertTrue(np.isnan(y["p_win"][0]))
        self.assertFalse(assess(None, x, np.ones(3) * 100, 0)["rank"].any())

    def test_predict_constant_and_empirical_prior(self):
        a = np.array([0, 0, 6, 6])
        np.testing.assert_allclose(predict(0.2, np.ones((2, 3))), 0.2)
        p = reference(
            a,
            np.array([1, 0, 1, 1]),
            np.array([1, np.nan, 0, 0]),
            np.array([0.04, 0, -0.02, 0.02]),
        )
        np.testing.assert_allclose(p, [0.75, 0.50, 0.75])

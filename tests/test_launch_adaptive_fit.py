import unittest
from dataclasses import replace

import numpy as np
from test_launch_adaptive_features import NAMES, frame

from research_launch_adaptive_features import FACTORS, LIFE, STEP, view
from research_launch_adaptive_fit import (
    COLUMNS,
    REFIT,
    TRAIN,
    Dataset,
    fit,
    fit_block,
    forecast,
    regress,
    split,
)
from research_launch_adaptive_label import Observation
from research_launch_day_source import DAY

T = 6000000


def sample(t, ret=0.02):
    q = view(t, NAMES, frame())
    y = np.array([ret, -0.01, 0.0])
    z = np.zeros(3)
    return Observation(q, y, y, np.array([1.0, 1.0, 0.0]), z, z, z, z, z)


class Fitting(unittest.TestCase):
    def test_horizon_gap_and_future_mutation(self):
        a, b, c = split(T)
        self.assertEqual(
            (a.stop - a.start, b.stop - b.start, c.stop - c.start),
            (10 * DAY, 10 * DAY, 3 * DAY),
        )
        self.assertEqual(a.stop + LIFE, b.start)
        self.assertEqual(b.stop + LIFE, c.start)
        self.assertEqual(c.stop + LIFE, T)
        self.assertEqual(T - TRAIN, a.start)
        q = sample(T)
        history = {
            t: replace(q, q=replace(q.q, tick=t)) for t in range(a.start, T, STEP)
        }
        self.assertIsNotNone(fit(T, history))
        m = fit(T, history)
        self.assertEqual(m.weights.shape, (2, len(FACTORS) + 1, len(COLUMNS)))
        self.assertAlmostEqual(m.weights[0, 0, 0], 0.01 / 3.0)
        self.assertAlmostEqual(m.weights[0, 0, -1], 0.5)
        history[T - LIFE] = sample(T - LIFE, 0.8)
        history[b.stop] = sample(b.stop, -1.0)
        history[T + STEP] = sample(T + STEP, -1.0)
        m2 = fit(T, history)
        np.testing.assert_array_equal(m.weights, m2.weights)
        np.testing.assert_array_equal(m.adjust, m2.adjust)
        del history[b.start]
        self.assertRaises(ValueError, fit, T, history)

    def test_equal_timestamp_weight_ties_and_partial_fills(self):
        x = np.zeros((5, 2))
        t = np.array([1, 1, 1, 1, 2])
        y = np.array([2.0, 2.0, 2.0, 2.0, 4.0])
        r = regress(x, y, t)
        self.assertAlmostEqual(r[0], 3.0)
        self.assertTrue(np.allclose(r[1:], 0.0))
        q = Dataset(
            t,
            x,
            np.column_stack(
                [
                    y,
                    y,
                    y,
                    np.array([1.0, 0.0, 0.0, 0.0, 1.0]),
                    np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
                ]
            ),
        )
        self.assertAlmostEqual(fit_block(q)[0, -1], 0.5)
        self.assertRaises(ValueError, regress, x, y, t[:2])
        self.assertRaises(ValueError, regress, x, np.full(len(y), np.nan), t)

    def test_ranges_probs_and_temporal_reuse(self):
        s = sample(T)
        hist = {
            t: replace(s, q=replace(s.q, tick=t))
            for t in range(T - TRAIN, T - LIFE, STEP)
        }
        m = fit(T, hist)
        a = forecast(s.q, m)
        self.assertTrue(np.all((a["low"] <= a["median"]) & (a["median"] <= a["high"])))
        self.assertAlmostEqual(a["up"][0], 1 / 3.0)
        self.assertAlmostEqual(a["p_win"][0], 0.5)
        self.assertAlmostEqual(a["p_fill"][0], 2.0 / 3.0)
        self.assertTrue(np.all(a["rank"] > 0))
        self.assertTrue(np.allclose(a["expected"], 0.02))
        self.assertRaises(ValueError, forecast, replace(s.q, tick=T - STEP), m)
        self.assertRaises(ValueError, forecast, replace(s.q, tick=T + REFIT), m)
        z = forecast(s.q, None)
        self.assertTrue(np.isnan(z["up"]).all())
        self.assertFalse(z["rank"].sum())
        with_missing = replace(s, net=np.full(3, np.nan))
        empty = {
            t: replace(with_missing, q=replace(s.q, tick=t))
            for t in range(T - TRAIN, T - LIFE, STEP)
        }
        self.assertIsNone(fit(T, empty))

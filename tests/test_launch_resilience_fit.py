"""Forecast populations, mixed-density clocks and strictly delayed selection."""

import unittest

import numpy as np

from research_launch_adaptive_features import STEP
from research_launch_day_source import DAY, origin
from research_launch_resilience_fit import (
    clock_weights,
    describe,
    estimate,
    forecast,
    intervals,
)


class Forecast(unittest.TestCase):
    def test_each_day_and_within_day_slice_has_equal_weight(self):
        t = origin("2023-07-21")
        ticks = t + np.asarray([0, 0, STEP, DAY, DAY])
        w = clock_weights(ticks, t)
        np.testing.assert_allclose(w, [0.125, 0.125, 0.25, 0.25, 0.25])
        data = {
            "tick": ticks,
            "net": np.array([-0.06, 0.08, 0.10, 0.0, 0.0]),
            "event": np.array([-1, 0, 1, np.nan, np.nan]),
            "fill": np.array([1.0, 1.0, 1.0, 0.0, 0.0]),
            "change": np.array([-0.20, 0.03, 0.12, 0.01, -0.01]),
        }
        q = describe(data, t)
        self.assertEqual((q["rows"], q["filled"]), (5, 3))
        self.assertAlmostEqual(q["expected"], 0.0275)
        self.assertAlmostEqual(q["conditional"], 0.055)
        self.assertAlmostEqual(q["p_fill"], 0.5)
        self.assertAlmostEqual(q["p_hit"], 0.5)
        self.assertAlmostEqual(q["p_win"], 0.75)
        self.assertAlmostEqual(q["p_up"], 0.625)
        self.assertEqual((q["low"], q["median"], q["high"]), (-0.20, 0.01, 0.12))
        self.assertRaises(ValueError, clock_weights, ticks[::-1], t)

    def test_all_four_blocks_required_and_strict_prior_purge(self):
        t = origin("2023-07-21")
        bounds = intervals(t)
        self.assertEqual(bounds[0][0], t - 24 * DAY - 144)
        self.assertEqual(bounds[3][1], t - 144)
        ticks = np.array([a for a, b in bounds] + [t - 144, t, t + DAY])
        z = {
            "tick": ticks,
            "group": np.full(7, 3),
            "net": np.array([0.1, 0.01, -0.01, 0.02, -0.9, -0.5, -0.5]),
            "fill": np.ones(7),
            "change": np.ones(7),
            "event": np.zeros(7),
        }
        a = estimate(z, t)
        self.assertEqual(a["allowed"], 1)
        self.assertEqual(a["rows"][3], 4)
        self.assertAlmostEqual(a["expected"][3], 0.03)
        self.assertTrue(np.isnan(a["p_win"][0]))
        z["net"][4:] = 100
        self.assertAlmostEqual(estimate(z, t)["expected"][3], 0.03)
        z["net"][0] = -0.1
        self.assertEqual(estimate(z, t)["allowed"], 0)
        z["net"][0] = 0.1
        z["group"][2] = 4
        self.assertEqual(estimate(z, t)["allowed"], 0)

    def test_no_fills_does_not_imply_known_loss_probability(self):
        t = origin("2024-07-21")
        q = describe(
            {
                "tick": np.array([t]),
                "net": np.array([0.0]),
                "fill": np.array([0.0]),
                "change": np.array([0.02]),
                "event": np.array([np.nan]),
            },
            t,
        )
        self.assertEqual(q["expected"], 0.0)
        self.assertTrue(np.isnan(q["p_win"]) and np.isnan(q["p_hit"]))

    def test_selected_ranks_do_not_promote_replacements(self):
        t = origin("2023-07-21")
        s = {
            "group": np.array([3, 3, 4, 5, 0, 1, 2]),
            "local_rank": np.array([2, 1, 0, 0, 1, 0, 0]),
            "regime": np.array([1, 1, 1, 1, 0, 0, 0]),
            "tick": t + np.array([0, 0, 0, 0, 6, 6, 6]),
        }
        model = estimate(
            {
                "tick": np.array([], dtype=int),
                "group": np.array([], dtype=int),
                **{k: np.array([]) for k in ("fill", "net", "event", "change")},
            },
            t,
        )
        p = forecast(s, model)
        self.assertEqual(p["rank"].sum(), 0)
        self.assertEqual(p["raw_rank"].tolist(), [2, 1, 0, 0, 0, 0, 0])
        self.assertTrue(np.all(np.isnan(p["p_win"])))
        model["allowed"] = 1
        self.assertEqual(forecast(s, model)["rank"].tolist(), [2, 1, 0, 0, 0, 0, 0])
        s["tick"][0] = t - 6
        self.assertRaises(ValueError, forecast, s, model)

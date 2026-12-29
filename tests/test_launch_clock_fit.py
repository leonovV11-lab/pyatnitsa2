"""The only change is the set of test hours."""

import unittest
from unittest.mock import patch

import numpy as np

import research_launch_clock_fit as c


def sample(w, ticks):
    n = len(ticks)
    x = {
        "week": np.array(w),
        "tick": np.array(ticks),
        "parent": np.array("ref"),
        "asset": np.arange(n),
        "net": np.resize(np.array([0.25, -0.5]), n),
        "early": np.ones(n, bool),
        "select": np.ones(n, bool),
        "features": np.ones((n, 4)),
        "background": np.zeros((n, 2)),
        "momentum": np.ones((n, 5)),
        "turnover": np.ones(n),
    }
    context = {
        "week": w,
        "keys": np.array("ref"),
        "spot": np.repeat(np.arange(42.0)[:, None], 2, 1),
    }
    return x, context, {"net": x["net"], "entry_cap": np.ones(n)}


class Matched(unittest.TestCase):
    def test_identical_clock_rows_needed_with_prior_training(self):
        hist = {w: sample(w, [0, 288]) for w in range(-16, -1)}
        x, z, _ = sample(0, [0, 48, 288, 720])
        mid = np.tile([0.5, 0.5, 0.5, 0.5, 0.25, 0.0], (2, 1))

        def fit(a, y, weights, test, binary):
            self.assertEqual(a.shape[1], test.shape[1])
            np.testing.assert_array_equal(test[:, 9], [0.0, 1.0, 6.0, 15.0])
            return np.full(len(test), 0.5)

        with patch("research_launch_payoff.tree", side_effect=fit):
            got = c.matched(0, hist, x, z, mid)
            self.assertEqual(got.shape, (4, 6))
            x["net"][:] = 999
            np.testing.assert_array_equal(c.matched(0, hist, x, z, mid), got)
            with self.assertRaises(AssertionError):
                c.matched(0, hist, x, z, mid + 0.01)
            with self.assertRaises(ValueError):
                c.matched(0, {**hist, -1: sample(-1, [0, 288])}, x, z, mid)
            x["tick"][1] = 49
            with self.assertRaises(ValueError):
                c.matched(0, hist, x, z, mid)

    def test_prediction_boundary_omits_all_current_labels(self):
        x, z, _ = sample(0, [0, 48, 288, 720])
        x["future_net"] = np.zeros(4)
        with patch.object(c, "predict", return_value=np.zeros((4, 6))) as m:
            c.matched(0, {}, x, z, np.zeros((2, 6)))
            xx = m.call_args.args[2]
            self.assertTrue({"early", "net", "future_net"}.isdisjoint(xx))
            self.assertEqual(m.call_args.kwargs["clock"], c.CLOCK)

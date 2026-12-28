"""Causal and estimation contracts for the weekly horizon study."""

import unittest
from unittest.mock import patch

import numpy as np

import research_launch_horizon_model as h


def sample(w=0):
    x = {
        "week": np.array(w),
        "asset": np.array([1, 2, 1, 2]),
        "tick": np.array([0, 0, 288, 288]),
        "features": np.arange(8.0).reshape(4, 2),
        "turnover": np.array([100000.0, 20000, 9000, 3500]),
        "momentum": np.arange(20.0).reshape(4, 5),
        "background": np.zeros((4, 2)),
        "early": np.array([True, False, False, True]),
        "net": np.array([2.0, -1, 0.0, 0.04]),
        "parent": np.array("identity"),
        "select": np.array([True, False, True, True, True]),
    }
    c: dict[str, np.ndarray] = {
        k: np.zeros((42, 2)) for k in ("spot", "rates", "network", "macro", "news")
    }
    c.update(
        week=np.array(w),
        keys=np.array("identity"),
        pay=np.ones((5, 2)),
        mentions=np.arange(5)[:, None],
    )
    return x, c


class WeeklyModel(unittest.TestCase):
    def test_no_winsorization_skipped_attempt_is_zero(self):
        x, _ = sample()
        market, y, weight = h.labels(x)
        np.testing.assert_allclose(market, [[0.5, 0.5, 0.5], [0.5, 0.5, 0.02]])
        np.testing.assert_allclose(y[:, 2], [1.5, -1.5, -0.02, 0.02])
        np.testing.assert_allclose(weight, 0.5)

    def test_context_must_match_and_daily_slice_is_causal(self):
        x, c = sample()
        x["parent"] = "identity"
        c["spot"][6] = 21.0
        a, b = h.view(x, c, "spot")
        self.assertEqual(a.shape, (2, 5))
        self.assertEqual(b.shape, (4, 7))
        np.testing.assert_array_equal(a[:, 0], [0.0, 21.0])
        _, b = h.view(x, c, "world")
        np.testing.assert_array_equal(b[:, -1], [0, 2, 3, 4])
        c["keys"] = np.array("shift")
        with self.assertRaises(ValueError):
            h.view(x, c, "spot")

    def test_embargo_and_rows_order(self):
        self.assertEqual(list(h.window(0)), list(range(-16, -1)))
        self.assertEqual(list(h.window(103)), list(range(76, 102)))
        x, c = sample()
        with self.assertRaises(ValueError):
            h.forecast(0, {-1: sample(-1)}, x, c)
        for ticks in ([288, 288, 0, 0], [0, 0, 24, 24], [0, 0, 0, 288]):
            x["tick"] = np.array(ticks)
            with self.assertRaises(ValueError):
                h.view(x, c, "spot")

    def test_current_outcomes_and_future_ticks_cannot_change_earlier_result(self):
        def stub(a, y, weight, b):
            self.assertAlmostEqual(weight.mean(), 1.0)
            return b[:, :1] * np.array([[0.1, 0.2, 0.001]])

        x, c = sample()
        history = {k: sample(k) for k in h.window(0)}
        with patch.object(h.v8, "trees", side_effect=stub):
            p = h.forecast(0, history, x, c)
            for k in ("early", "net"):
                del x[k]
            x["features"][2:] = 555.0
            c["spot"][6:] = 888.0
            q = h.forecast(0, history, x, c)
            for name in ("spot", "world"):
                np.testing.assert_allclose(p[name][:2], q[name][:2], rtol=0, atol=1e-12)
                np.testing.assert_allclose(p[name][:2, 2].mean(), 0.38)

    def test_no_history_with_misdated_week(self):
        x, c = sample()
        hist = {k: sample(k) for k in h.window(0)}
        hist[-2] = sample(0)
        with self.assertRaises(ValueError):
            h.forecast(0, hist, x, c)

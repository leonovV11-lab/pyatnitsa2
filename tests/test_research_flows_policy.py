"""Check portfolio risk contributions, publication lags and drawdown adaptation."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_options_data import market

from research_experts_data import DAY, WARM
from research_flows_data import Flow
from research_flows_policy import MODES, brake, equal_risk, exposure, order
from research_joint_data import TEST


def series(n=20, weeks=3):
    p = market(n=n, weeks=weeks, first=TEST)
    days = np.arange(-90, 7 * weeks) * DAY + TEST
    x = np.zeros((len(days), 2))
    x[:, 0] = 2.0
    x[:, 1] = -1.0
    return p, Flow(days.astype(np.int64), x)


class Allocation(unittest.TestCase):
    def test_equalizes_variance_contributions(self):
        for matrix in (
            np.diag([0.01, 0.04, 0.16]),
            np.array(
                [[0.09, 0.025, -0.03], [0.025, 0.04, -0.005], [-0.03, -0.005, 0.09]]
            ),
        ):
            w = equal_risk(matrix)
            rc = w * (matrix @ w)
            self.assertTrue((w > 0).all())
            self.assertAlmostEqual(float(w.sum()), 1.0)
            np.testing.assert_allclose(rc, rc.mean(), rtol=1.0e-9)
        np.testing.assert_allclose(
            equal_risk(np.diag([0.01, 0.04, 0.16])), np.array([4.0, 2.0, 1.0]) / 7
        )
        for t in (
            np.ones((2, 2)),
            np.array([[3.0, 0], [1.0, 2.0]]),
            np.array([[np.inf]]),
            np.array([1.0, 2.0]),
            np.diag([0.0, 1.0]),
        ):
            with self.assertRaises(ValueError):
                equal_risk(t)

    def test_brake_recovers_after_old_peak(self):
        self.assertEqual(brake([1000.0, 800.0]), 0.0)
        self.assertEqual(brake([100.0, 92.0]), 1.0)
        self.assertAlmostEqual(brake([100, 86]), 0.5)
        self.assertEqual(brake([100, 78]), 0.0)
        self.assertEqual(brake([100.0] + [78.0] * 63), 1.0)
        self.assertEqual(brake([0]), 0.0)
        with self.assertRaises(ValueError):
            brake([100, -1])

    def test_flat_month_is_not_a_positive_trend(self):
        p, v = series(n=3)
        x = p.x.copy()
        q = np.exp(np.random.default_rng(0).normal(0, 0.1, 85))
        q[-1] = q[-29] = 1
        q[-57] = 0.9
        for k in range(3):
            for field in (0, 1, 2, 3, 4, 5, 7):
                x[WARM - 85 : WARM, k, field] = q
        other = replace(p, x=x)
        self.assertFalse(order(other, v, 0, [1000.0], "primary")[0].any())

    def test_cash_on_unknowable_inputs(self):
        for k, expected in (
            ("primary", 0.85),
            ("reverse", 0.15),
            ("constant", 0.5),
            ("plain", 1.0),
        ):
            self.assertAlmostEqual(exposure(np.array([0.5, 0.2]), k), expected)
        self.assertEqual(exposure(np.array([0.9, np.nan]), "primary"), 0)
        self.assertEqual(exposure(np.array([0.9, np.nan]), "plain"), 1.0)
        with self.assertRaises(ValueError):
            exposure(np.array([1, 1]), "invented")

    def test_future_changes_do_not_change_monday_decision(self):
        p, v = series()
        y = p.x.copy()
        y[WARM:, :, :6] *= 0.3
        y[WARM:, :, 7] *= 0.3
        flow = v.x.copy()
        flow[v.days > TEST - 4 * DAY] = 200
        other = Flow(v.days, flow)
        for k in MODES:
            target, view = order(p, v, 0, [1000.0], k)
            after, next_view = order(replace(p, x=y), other, 0, [1000.0], k)
            np.testing.assert_array_equal(target, after)
            self.assertEqual(view, next_view)
            self.assertLessEqual(np.count_nonzero(target), 8)
            self.assertLessEqual(target.sum(), 1.0 + 1e-12)
            if k not in ("majors", "unscaled"):
                self.assertLessEqual(view["vol"], 0.0600000001)
            if k != "majors":
                self.assertLessEqual(target.max(), 0.35)
        self.assertTrue(order(p, v, 0, [1000.0], "primary")[0].any())
        self.assertFalse(order(p, v, 0, [1000.0, 750.0], "primary")[0].any())
        self.assertTrue(order(p, v, 0, [1000.0, 750.0], "unbraked")[0].any())
        with self.assertRaises(ValueError):
            order(p, v, -1, [1000.0], "primary")

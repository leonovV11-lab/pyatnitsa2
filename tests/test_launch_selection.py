"""Verify selection bias accounting without inspecting this week's outcomes."""

import unittest

import numpy as np

from research_launch_payoff import combine
from research_launch_selection import (
    apply,
    available,
    decisions,
    factors,
    leaders,
    realized,
)


def sample():
    x = {
        "tick": np.array([0, 0, 0, 48, 48, 48]),
        "names": np.array(["X", "Y", "Z"]),
        "asset": np.tile(np.arange(3), 2),
        "turnover": np.full(6, 100000.0),
        "week": np.array(52),
    }
    c = {"week": np.array(52), "spot": np.zeros((42, 4))}
    c["spot"][0, 1] = 0.1
    p = combine(np.tile([1.0, 0.5, 0.08, 0.04], (6, 1)))
    return x, c, p


class LeaderCalibration(unittest.TestCase):
    def test_coverage_and_embargo(self):
        self.assertEqual(list(available(52)), list(range(25, 51)))
        self.assertEqual(list(available(-105)), list(range(-113, -106)))
        self.assertEqual(list(available(-94)), list(range(-113, -95)))
        self.assertEqual(list(available(102)), list(range(75, 101)))
        for w in (-106, -93, 51, 103):
            with self.assertRaises(ValueError):
                available(w)
        x, c, p = sample()
        a = leaders(x, c, p)
        summary = realized(a, np.zeros(6))
        hist = {u: summary for u in available(52)}
        factors(hist, 52)
        with self.assertRaises(ValueError):
            factors({**hist, 51: summary}, 52)
        with self.assertRaises(ValueError):
            factors(dict(list(hist.items())[1:]), 52)

    def test_both_signs_and_cash_volume_weighting(self):
        x, c, p = sample()
        x["turnover"][1] = 50000.0
        x["turnover"][2] = 25000.0
        a = leaders(x, c, p)
        # Two leaders on each slice, regardless of whether either will be bought.
        np.testing.assert_array_equal(a["top"], [1, 1, 0, 1, 1, 0])
        v = realized(a, np.array([0.12, -0.02, 100.0, 0.0, -0.12, 100.0]))
        # columns: count, expected gains and losses, realized gains and losses
        np.testing.assert_allclose(v, [[2, 8, 4, 0, 12], [2, 6, 3, 12, 1]])
        k = factors({u: v for u in available(52)}, 52)
        r = decisions(x, a, k)
        self.assertEqual(r["leaders"][0], {0: [0, 1], 48: [3, 4]})
        self.assertEqual(r["regime"][0], {0: [0, 1]})
        self.assertEqual(r["pooled"][0], {})
        np.testing.assert_allclose(k["up"]["gain"], 2.0)
        np.testing.assert_allclose(k["up"]["loss"], 1 / 3)
        np.testing.assert_allclose(k["pooled"]["gain"], 12 / 14)

    def test_no_support_means_no_signal_and_no_backfill(self):
        x, c, p = sample()
        a = leaders(x, c, p)
        k = factors({u: np.zeros((2, 5)) for u in available(52)}, 52)
        self.assertFalse(k["up"]["valid"])
        self.assertFalse(apply(a, k, "regime").any())
        self.assertEqual(decisions(x, a, k)["regime"][0], {})
        self.assertEqual(len(decisions(x, a, k)["frequent"][0][0]), 3)

    def test_hindsight_and_quote_errors(self):
        x, c, p = sample()
        a = leaders(x, c, p)
        x["net"] = np.array([4.0, 5.0, 0.0, 0.0, 0.0, 0.0])
        x["early"] = np.ones(6)
        z = leaders(x, c, p)
        for key in a:
            np.testing.assert_array_equal(a[key], z[key])
        for invalid in [np.ones(1), np.full(6, -2.0), np.full(6, np.nan)]:
            with self.assertRaises(ValueError):
                realized(a, invalid)
        c["spot"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            leaders(x, c, p)

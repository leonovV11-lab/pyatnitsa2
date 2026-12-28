"""Executable portfolio constraints and eligibility tests."""

import unittest

import numpy as np

import research_launch_horizon_study as s


def data():
    return {
        "asset": np.array([0, 1, 2, 0, 1]),
        "names": np.array(["CCC", "BBB", "AAA"]),
        "tick": np.array([0, 0, 0, 288, 288]),
        "turnover": np.array([1e6, 1e4, 1e5, 1e5, 1e5]),
        "reference": np.ones(5),
    }


class Ranks(unittest.TestCase):
    def test_expected_dollars_first_then_name(self):
        x = data()
        plan, rank, ev, ok = s.rank(x, np.array([0.05, 0.1, 0.05, -0.03, 0.0]), False)
        self.assertEqual(plan, {0: [2, 0, 1]})
        np.testing.assert_array_equal(rank, [2, 3, 1, 2, 1])
        np.testing.assert_array_equal(ok, [True, True, True, False, False])
        np.testing.assert_allclose(ev, [5, 1, 5, -3, 0])

    def test_controls_are_fixed_ex_ante(self):
        x = data()
        net = np.array([0.05, 0.1, 0.05, -0.03, 0.0])
        self.assertEqual(s.rank(x, net, True)[0], {0: [2, 0, 1], 288: [4, 3]})
        self.assertEqual(
            s.rank(x, net, True, momentum=True)[0], {0: [1, 2, 0], 288: [4, 3]}
        )
        with self.assertRaises(ValueError):
            s.rank(x, net[:4], False)
        with self.assertRaises(ValueError):
            s.rank(x, net * np.nan, True)

    def test_different_exit_same_entry_intent(self):
        x = data()
        x.update({k: np.ones(5) for k in s.fields() if k not in x})
        x.update({"daily_" + k: np.arange(5.0) for k in s.PATH})
        x["net"] = np.ones(5)
        d = s.exits(x, "daily")
        self.assertEqual(d["exit"][3], 3)
        self.assertEqual(x["exit"][3], 1)
        self.assertEqual(d["stress_exit"][4], 1)
        _, rows, plan = s.pack(52, d, {0: [2, 0], 288: [4]})
        self.assertEqual(plan, {0: [0, 1], 288: [2]})
        np.testing.assert_array_equal(rows["asset"], [2, 0, 1])

    def test_quality_includes_no_fills_and_distinguishes_gross(self):
        stats = s.score(
            np.array([True, False]),
            np.array([0.0, -0.02]),
            np.array([[0.5, 0.7, 0.01, 0.0], [0.5, 0.8, 0.07, 0.0]]),
            np.ones(2, dtype=bool),
        )
        self.assertEqual(stats["n"], 2)
        self.assertAlmostEqual(stats["net"], -0.01)
        self.assertAlmostEqual(stats["predicted_net"], 0.04)
        self.assertAlmostEqual(stats["positive"], 0.0)
        self.assertAlmostEqual(stats["brier_positive"], 0.565)

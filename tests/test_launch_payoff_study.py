import unittest

import numpy as np

from research_launch_payoff_study import arrays, diagnosis


class OutcomeGroups(unittest.TestCase):
    def test_hits_and_profit_use_different_denominators(self):
        p = np.array(
            [
                [0.0, 0.5, 0.2, 0.1, 0.0, 0.0],
                [1.0, 0.2, 0.2, 0.1, 0.2, -0.04],
                [1.0, 0.5, 0.2, 0.1, 0.5, 0.05],
            ]
        )
        d = {
            "entry_cap": np.array([0.0, 2.0, 1.0]),
            "net": np.array([0.0, 0.08, -0.03]),
            "budget": np.full(3, 100.0),
        }
        a = arrays(
            d,
            p,
            np.ones(3, bool),
            np.array([0.0, 20.0, 70.0]),
            np.array([0.0, 2.0, -1.0]),
        )
        r = diagnosis(a, np.ones(3, bool))
        self.assertAlmostEqual(r["positive"], 1 / 3)
        self.assertAlmostEqual(r["positive_if_filled"], 1 / 2)
        self.assertAlmostEqual(r["predicted_if_filled"], 0.35)
        self.assertAlmostEqual(r["filled"], 2 / 3)
        self.assertAlmostEqual(r["net"], 0.05 / 3)
        self.assertAlmostEqual(r["settled_pnl"], 1.0)
        self.assertAlmostEqual(r["expected_reserved"], 2.7)
        self.assertAlmostEqual(r["gain"], 0.08)
        self.assertAlmostEqual(r["loss"], 0.03)
        self.assertAlmostEqual(r["brier_positive"], (0.8**2 + 0.5**2) / 3.0)

    def test_empty_and_skip_only(self):
        d = {"entry_cap": np.zeros(2), "net": np.zeros(2), "budget": np.ones(2)}
        a = arrays(d, np.zeros((2, 6)), np.ones(2, bool), np.zeros(2), np.zeros(2))
        self.assertEqual(diagnosis(a, np.ones(2, bool))["positive_if_filled"], None)
        self.assertEqual(diagnosis(a, np.zeros(2, bool)), {"n": 0})

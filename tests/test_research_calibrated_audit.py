"""Guard the causal interpretation of the old selection funnel."""

import unittest

from research_calibrated_audit import cluster_mean, decompose, stage


class AuditTest(unittest.TestCase):
    def test_probability_gate_and_matched_week_baseline(self):
        rows = [
            {
                "stamp": i,
                "venue": "k",
                "reason": r,
                "selected": sel,
                "actual": a,
                "model_net": u,
                "p_net": p,
                "p_up": p + 0.04,
                "ledger": y,
            }
            for i, r, sel, a, u, p, y in (
                (1, "candidate", True, 0.003, -0.004, 0.6, False),
                (1, "probability", False, 0.02, 0.013, 0.4, None),
                (1, "liquidity", False, 0.3, 0.29, 0.5, None),
                (2, "candidate", True, 0.008, 0.001, 0.8, True),
                (2, "history", False, 0.1, 0.09, 0.6, None),
            )
        ]
        d = decompose(rows, [1, 2])
        self.assertEqual(d["selected"]["n"], 2)
        self.assertEqual(d["viable"]["n"], 3)
        self.assertAlmostEqual(d["price_error"], -0.26)
        self.assertAlmostEqual(d["cost_error"], 0.46)
        self.assertAlmostEqual(d["gap"], 0.2)
        self.assertAlmostEqual(d["matched"]["p"], 0.65)
        self.assertAlmostEqual(d["matched"]["win"], 0.75)
        self.assertAlmostEqual(d["uplift_expected"], 0.05)
        self.assertAlmostEqual(d["uplift_real"], -0.25)
        self.assertEqual(d["gross_only"], 1)
        self.assertAlmostEqual(stage(rows)["wins"], 4)

    def test_coincident_assets_are_not_independent_weeks(self):
        x = [(1, 0.1), (1, 0.3), (2, 0.8), (3, 0.35), (4, 0.45)]
        a = cluster_mean(x, [1, 2, 3, 4, 5, 6])
        b = cluster_mean(x * 20, [1, 2, 3, 4, 5, 6])
        for key in ("mean", "lo", "hi"):
            self.assertAlmostEqual(a[key], b[key])
        self.assertAlmostEqual(a["mean"], 0.4)
        self.assertIsNone(cluster_mean([], [1, 2])["mean"])
        self.assertIsNone(cluster_mean(x[:3], [1, 2])["lo"])
        with self.assertRaises(ValueError):
            cluster_mean(x, [2, 3])

    def test_ledger_and_model_outcomes_separated(self):
        rows = [
            {
                "stamp": 1,
                "venue": "k",
                "reason": "candidate",
                "selected": True,
                "actual": 0.0071,
                "model_net": 0.0001,
                "p_net": 0.6,
                "p_up": 0.7,
                "ledger": False,
            }
        ]
        d = decompose(rows, [1])
        self.assertAlmostEqual(d["gap"], 0.6)
        self.assertEqual(d["rounding_flips"], 1)
        self.assertAlmostEqual(
            d["price_error"] + d["cost_error"] + d["execution_error"], 0.6
        )

import unittest

import numpy as np

from research_launch_day_report import ceilings, comparison, feasibility, quality


class DailyEvidence(unittest.TestCase):
    def test_small_dollar_market_defeats_compounding(self):
        r = [
            {
                "date": f"2023-01-0{i + 1}",
                "upper": 0.08,
                "wide": 0.20,
                "max_cash": 53.0,
                "max_cash_wide": 54.0,
                "max_cash_no_cost": 55.0,
                "required_profit": 50 * 1.05**i,
            }
            for i in range(3)
        ]
        b = feasibility(r)
        self.assertEqual(b["too_little_movement"], 0)
        self.assertEqual(b["too_little_fixed"], 0)
        self.assertEqual(b["miss_path"], 1)
        self.assertEqual(b["first_infeasible"], "2023-01-03")
        self.assertAlmostEqual(b["strict_equity_cap"], 1159)
        self.assertAlmostEqual(b["wide_equity_cap"], 1162)
        r[0]["upper"] = 0.04999
        self.assertEqual(feasibility(r)["too_little_movement"], 1)
        self.assertRaises(ValueError, feasibility, [])
        r[0]["wide"] = 0.0
        self.assertRaises(ValueError, feasibility, r)

    def test_comparison_uses_same_reported_days(self):
        a = np.arange(42, dtype=float) * 0.001
        b = a + 0.01
        q = comparison(b, a)
        np.testing.assert_allclose([q["average"], q["low"], q["high"]], [0.01] * 3)
        self.assertRaises(ValueError, comparison, a, b[:5])

    def test_outcome_score_denominators(self):
        z = np.zeros(4)
        x = {
            "tick": np.arange(4),
            "p_up": z + 0.7,
            "q10": z - 0.01,
            "q90": z + 0.01,
            "q50": z,
            "p_win": z + 0.25,
            "initial_win": z + 0.5,
            "p_fill": z + 0.4,
            "status": np.array([0, 0, 3, 1]),
            "pnl": np.array([-3.0, 1.0, 0.0, 0.0]),
            "reserve": z + 100.0,
            "price_change": np.array([0.01, -0.01, 0.09, np.nan]),
            "net": z + 0.02,
            "initial_net": z + 0.04,
        }
        row = quality(x, np.ones(4, bool))
        self.assertEqual(row["n"], 4)
        self.assertEqual(row["labels"], 3)
        self.assertAlmostEqual(row["fill_rate"], 0.5)
        self.assertAlmostEqual(row["observed_win"], 0.5)
        self.assertAlmostEqual(row["observed_net"], -0.005)
        self.assertAlmostEqual(row["net_mae"], 0.025)
        self.assertAlmostEqual(row["dir_brier"], (0.3**2 * 2 + 0.7**2) / 3)
        self.assertAlmostEqual(row["covered"], 2 / 3)
        self.assertIsNone(quality(x, z.astype(bool))["fill_rate"])
        self.assertIsNone(quality(x, x["status"] > 0)["observed_win"])

    def test_limits_allow_no_reinvestment_within_block(self):
        a = np.ones(17) * 0.01
        r = ceilings(a, a * 3, np.ones(17) * 1000.0)
        self.assertAlmostEqual(r["upper"], 0.009)
        self.assertAlmostEqual(r["wide"], 0.027)
        self.assertAlmostEqual(r["max_cash"], 0.16)
        self.assertRaises(ValueError, ceilings, a * 4, a, np.ones_like(a))

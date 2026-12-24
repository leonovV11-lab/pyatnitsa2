import unittest

from research_forecast_quality import evaluate, hac, interval_loss, quality


def pred(week=1):
    return {
        "stamp": week,
        "status": "local",
        "direction": "up",
        "p_up": 0.7,
        "p_net": 0.65,
        "low": -0.1,
        "median": 0.02,
        "high": 0.12,
        "close": 12.0,
    }


BASE = {"p_up": 0.5, "p_net": 0.5, "low": -0.15, "high": 0.15, "median": 0.0}


class ForecastMetrics(unittest.TestCase):
    def test_scores(self):
        r = evaluate(pred(), 100.0, 110.0, BASE)
        self.assertAlmostEqual(r["actual"], 0.1)
        self.assertAlmostEqual(r["brier"], 0.09)
        self.assertAlmostEqual(r["absolute_error"], 0.08)
        self.assertTrue(r["in_range"])
        self.assertTrue(r["correct"])
        self.assertAlmostEqual(r["interval_loss"], 0.22)
        self.assertAlmostEqual(interval_loss(-0.1, 0.12, -0.2), 1.22)
        self.assertAlmostEqual(interval_loss(-0.1, 0.12, 0.22), 1.22)
        self.assertEqual(evaluate(pred(), 10.0, 10.0, BASE)["actual_direction"], "flat")

    def test_missing_is_counted(self):
        rows = [
            evaluate(pred(), float("nan"), 110.0, BASE),
            evaluate(pred(), 100.0, float("nan"), BASE),
            evaluate(dict(pred(), status="no_quote", p_up=None), 100.0, 110.0, BASE),
            evaluate(pred(), 100.0, 105.0, BASE),
        ]
        q = quality(rows)
        self.assertEqual(
            (q["issued"], q["scored"], q["missing_entry"], q["missing_exit"]),
            (3, 1, 1, 1),
        )
        self.assertAlmostEqual(q["brier_skill"], 1 - 0.3**2 / 0.5**2)
        self.assertIsNone(quality([])["brier"])

    def test_weekly_uncertainty(self):
        rows = [evaluate(pred(i), 100, 110.0, BASE) for i in range(6)]
        rows.extend([evaluate(pred(7), 100.0, 90.0, BASE) for _ in range(6)])
        q = quality(rows)
        self.assertEqual(q["weeks"], 7)
        self.assertAlmostEqual(q["weekly_delta"]["mean"], (6 * (-0.16) + 0.24) / 7)
        self.assertEqual(hac([0.5] * 12)["lo"], 0.5)
        self.assertIsNone(hac([0.5] * 2)["lo"])

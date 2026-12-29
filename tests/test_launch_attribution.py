import unittest

from research_launch_attribution import compare, contrasts, money


def point(asset, amount, net, signal=0):
    return {
        "asset": asset,
        "hourly_usdt": amount,
        "net": net,
        "signal": signal,
        "scored": 1,
    }


class Attribution(unittest.TestCase):
    def test_closest_by_ratio_and_exclude_every_signal(self):
        rows = [
            point("X", 20, -0.2, 1),
            point("Y", 18, 0.2, 1),
            point("B", 12, 0.2),
            point("A", 30, 0),
            point("C", 30, -1),
        ]
        result = list(compare(rows, 1))
        # Multiplicative distance from 20 chooses 30, ties go to A.
        self.assertEqual(result[0]["closest"], 0)
        self.assertEqual(result[0]["controls"], 1)
        self.assertAlmostEqual(result[0]["others"], -0.8 / 3)
        self.assertEqual(result[1]["closest"], 0.2)
        self.assertEqual(result[0]["signal"], -0.2)
        self.assertEqual(list(compare(rows[:2])), [])

    def test_reject_repeated_symbols_and_missing_outcomes(self):
        x = point("X", 20, 0.1)
        for bad in [
            x,
            {**x, "asset": "Z", "scored": 0},
            point("C", 0, -1),
            point("B", 5, "nan"),
        ]:
            with self.assertRaises(ValueError):
                list(compare([x, bad]))

    def test_week_weights_keep_empty_weeks(self):
        match = {"signal": 0.02, "closest": 0.01, "others": 0, "controls": 2}
        out = contrasts([[match, match], [], [match]] + [[] for _ in range(7)])
        self.assertAlmostEqual(out["mean_signal"], 0.02)
        self.assertEqual(out["pairs"], 3)
        self.assertEqual(out["active_weeks"], 2)
        self.assertAlmostEqual(out["difference_closest"]["difference"], 0.002)
        self.assertAlmostEqual(out["difference_others"]["difference"], 0.004)
        self.assertIsNone(contrasts([[]])["mean_signal"])

    def test_empty_weeks_have_no_estimate_of_break_even(self):
        empty = {"week": "2025-01-13", "begin": 1000, "end": 1000, "positions": 0}
        result = money([empty], [])
        self.assertEqual(result["gains_only_hits"], 0)
        self.assertEqual(result["peak_gains_only"], 0.0)
        self.assertIsNone(result["break_even_share_by_count"])

    def test_accounting_fixed_trades_includes_empty_weeks(self):
        week = {"week": "2025-01-06", "begin": 1000, "end": 1051, "positions": 0}
        empty = {"week": "2025-01-13", "begin": 1051, "end": 1051, "positions": 0}
        first = {
            "signal": "2025-01-06T00:00+03:00",
            "asset": "AAA",
            "pnl": 60,
            "gross": 62,
            "fees": 1,
            "impact": 1,
            "why": "limit",
        }
        second = dict(first, asset="BBB", pnl=-9, gross=-7, why="stop")
        result = money([week, empty], [first, second])
        self.assertAlmostEqual(result["break_even_share_by_count"], 9 / 69)
        self.assertAlmostEqual(result["peak_gains_only"], 0.06)
        self.assertEqual(result["gains_only_hits"], 1)
        self.assertEqual(result["positive_pnl"], 60.0)
        self.assertEqual(result["nonpositive_pnl"], -9.0)
        self.assertEqual(result["gross_hits"], 1)
        self.assertEqual(result["net_hits"], 1)
        self.assertEqual(result["hits_without_best"], 0)
        self.assertEqual(result["net_without_best"], -9)
        self.assertEqual(result["gross_losing_weeks"], 0)
        self.assertEqual(result["by_exit"]["stop"]["pnl"], -9)
        with self.assertRaises(ValueError):
            money([week, empty], [first])

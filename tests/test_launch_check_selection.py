import unittest

from research_launch_check_selection import inspect_factor, pair, reconstruct


class Audit(unittest.TestCase):
    def test_matured_only_with_separate_positive_negative_amounts(self):
        rows = [
            {
                "week": "2025-12-15",
                "decision": "2025-12-15T00:00+03:00",
                "rank": "1",
                "regime": "up",
                "asset": "X",
                "gain": "4",
                "loss": "1",
                "outcome": "-10",
            },
            {
                "week": "2025-12-15",
                "decision": "2025-12-15T00:00+03:00",
                "rank": "2",
                "regime": "up",
                "asset": "Y",
                "gain": "9",
                "loss": "7",
                "outcome": "20",
            },
        ]
        buckets = reconstruct(rows)
        factor = {
            "week": "2025-12-29",
            "first": "2025-06-23",
            "last": "2025-12-15",
            "weeks": "26",
            "regime": "up",
            "n": "2",
            "predicted_gain": "13",
            "predicted_loss": "8",
            "actual_gain": "20",
            "actual_loss": "10",
            "gain": str(20 / 13),
            "loss": str(10 / 8),
            "valid": "True",
        }
        ok = inspect_factor(factor, buckets)
        self.assertAlmostEqual(ok[0], 20 / 13)
        self.assertAlmostEqual(ok[1], 1.25)
        for corrupt in (
            {"last": "2025-12-22"},
            {"n": "1"},
            {"gain": "2.86"},
            {"actual_loss": "9"},
        ):
            with self.assertRaises(ValueError):
                inspect_factor({**factor, **corrupt}, buckets)
        with self.assertRaises(ValueError):
            reconstruct(rows * 2)

    def test_unit_and_probability_dimensions(self):
        r = {
            "p_fill": ".8",
            "p_win_if_filled": ".25",
            "mean_gain": ".12",
            "mean_loss": ".02",
            "p_positive": ".2",
            "raw_net": ".012",
        }
        a, b = pair(r)
        self.assertAlmostEqual(a, 0.024)
        self.assertAlmostEqual(b, 0.012)
        with self.assertRaises(ValueError):
            pair({**r, "p_positive": ".25"})

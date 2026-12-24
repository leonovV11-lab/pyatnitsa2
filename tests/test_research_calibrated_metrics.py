import unittest

from research_calibrated_metrics import Observation, Quality, compare_trades, observe
from research_forecast_data import FIRST, WEEK


def prediction(t, one=0.7, two=0.4) -> dict:
    b = {
        "p_net": two,
        "p_up": 0.5,
        "p_down": 0.5,
        "direction": "up",
        "prior_net": 0.5,
        "low": -0.11,
        "median": 0.02,
        "high": 0.10,
    }
    return dict(b, stamp=t, venue="a", symbol="A", p_net=one, p_up=0.75, v2=b)


class MetricsTest(unittest.TestCase):
    def test_correct_target_and_missing_fields(self):
        row = prediction(FIRST)
        a = observe(row, 1.0, 1.0071)
        self.assertGreater(a["proportional_net"], 0)
        self.assertLess(a["unit_net"], 0)
        self.assertEqual(a["outcome"], "scored")
        self.assertFalse(a["profitable"])
        self.assertEqual(observe(row, None, 1.0)["outcome"], "missing_entry")
        self.assertEqual(observe(row, 1.0, None)["outcome"], "missing_exit")
        self.assertEqual(
            observe(
                dict(row, p_up=None, p_net=None, v2=dict(row["v2"], p_net=None)),
                1.0,
                1.0,
            )["outcome"],
            "no_quote",
        )

    def test_same_events_paired_and_held_in_calendar(self):
        times = [FIRST + j * WEEK for j in range(6)]
        q = Quality()
        for t in times:
            r = prediction(t)
            result = observe(r, 1.0, 0.99)
            q.add(r, result)
        q.add(r, observe(r, None, 1.0))
        d = q.finish(times)
        self.assertEqual(d["scored"], 6)
        self.assertEqual(d["missing_entry"], 1)
        self.assertAlmostEqual(d["v1_brier"], 0.49)
        self.assertAlmostEqual(d["v2_brier"], 0.16)
        self.assertAlmostEqual(d["delta_brier"]["mean"], -0.33)
        self.assertAlmostEqual(d["vs_prior"]["mean"], -0.09)
        self.assertAlmostEqual(d["v1_p"], 0.7)
        self.assertEqual(sum(r["n"] for r in d["v2_bins"]), 6)
        self.assertEqual(d["win"], 0)
        self.assertIsNone(Quality().finish(times)["win"])

    def test_missing_exit_counted_as_book_loss_not_unfilled(self):
        q = Observation()
        t = FIRST
        r = prediction(t)
        q.add(r, None)
        q.add(r, {"net": -100, "signal": t, "venue": "a", "symbol": "A"})
        self.assertEqual(q.finish([t])["orders"], 2)
        self.assertEqual(q.finish([t])["trades"], 1)
        self.assertEqual(q.finish([t])["wins"], 0)
        self.assertIsNone(Observation().finish([t])["win"])
        with self.assertRaises(ValueError):
            q.add(r, {"net": -1, "signal": t, "venue": "b", "symbol": "A"})

    def test_filled_trade_calibration_is_grouped_before_ranking(self):
        q = Observation()
        for p1, p2, net in (
            (0.55, 0.32, -1),
            (0.56, 0.39, 1),
            (0.61, 0.45, -1),
            (1.0, 0.5, 0),
        ):
            q.add(
                prediction(FIRST, p1, p2),
                {"signal": FIRST, "symbol": "A", "venue": "a", "net": net},
            )
        d = q.finish([FIRST])
        self.assertEqual([b["bin"] for b in d["v1_bins"]], [5, 6, 9])
        self.assertEqual([b["n"] for b in d["v2_bins"]], [2, 1, 1])
        self.assertAlmostEqual(d["v1_bins"][0]["win"], 0.5)
        self.assertAlmostEqual(d["v1_bins"][0]["p"], 0.555)
        self.assertEqual(Observation().finish([FIRST])["v1_bins"], [])

    def test_weekly_summary_keeps_empty_weeks(self):
        a = {
            "weeks": [
                {"start": FIRST, "ratio": 0.03},
                {"start": FIRST + WEEK, "ratio": 0.0},
            ]
        }
        b = {
            "weeks": [
                {"start": FIRST, "ratio": -0.01},
                {"start": FIRST + WEEK, "ratio": 0.0},
            ]
        }
        self.assertAlmostEqual(compare_trades(a, b)["mean"], 0.02)
        with self.assertRaises(ValueError):
            compare_trades(a, {"weeks": b["weeks"][:-1]})

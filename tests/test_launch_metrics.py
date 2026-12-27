import unittest

import numpy as np

import research_launch_metrics as m


class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.actual = {
            "early": np.array([1, 0, 0, 1], bool),
            "entry": np.array([-1, 1, 1, 1]),
            "lead": np.array([60, 30, -1, 105]),
            "too_soon": np.array([0, 1, 0, 0], bool),
            "net": np.array([0.0, 0.01, -0.02, 0.03]),
            "change24": np.array([0.05, 0.02, np.nan, 0.1]),
            "in_price": np.array([0.0, 100.0, 100.0, 100.0]),
            "out_price": np.array([0.0, 102.0, 99.0, 104.0]),
            "asset": np.array([0, 1, 2, 0]),
            "tick": np.array([0, 0, 0, 48]),
        }
        self.pred = {
            "p_early": np.array([0.25, 0.75, 0.5, 1.0]),
            "p_positive": np.full(4, 0.5),
            "p_up": np.full(4, 0.7),
            "q10": np.full(4, -0.1),
            "q90": np.full(4, 0.05),
            "adjusted": np.full(4, -0.02),
            "rank": np.array([1, 2, 3, 1]),
        }

    def test_weighting_and_missing_values(self):
        s = m.Score()
        s.add(self.actual, self.pred, np.ones(4, bool), (0.4, 0.45))
        r = s.report()
        self.assertEqual(r["n"], 4)
        self.assertEqual(r["early"], 2)
        self.assertEqual(r["early_rate"], 0.5)
        self.assertEqual(r["positive"], 2)
        self.assertEqual(r["filled"], 3)
        self.assertEqual(r["up_count"], 3)
        self.assertEqual(r["mature"], 3)
        self.assertAlmostEqual(r["forecast_positive"], 0.5)
        self.assertAlmostEqual(r["mean_net"], 0.005)
        self.assertAlmostEqual(r["brier_early"], (0.75**2 + 0.75**2 + 0.5**2) / 4)
        self.assertAlmostEqual(r["interval_coverage"], 2 / 3)
        self.assertEqual(r["median_lead_min"], 82.5)
        self.assertEqual(sum(i["n"] for i in r["bins_early"]), 4)

    def test_disjoint_masks_recombine(self):
        a, b = m.Score(), m.Score()
        a.add(self.actual, self.pred, np.ones(4, bool), (0.2, 0.4))
        for keep in (self.actual["early"], ~self.actual["early"]):
            b.add(self.actual, self.pred, keep, (0.2, 0.4))
        self.assertEqual(a.report()["n"], b.report()["n"])
        self.assertAlmostEqual(a.report()["brier_early"], b.report()["brier_early"])

    def test_one_idea_per_asset_per_day(self):
        last = {}
        offer = np.array([1, 0, 1, 1], bool)
        s = m.separate(self.actual, offer, 0, last)
        np.testing.assert_array_equal(s, [1, 0, 1, 0])
        other = {**self.actual, "tick": np.array([288, 288, 288, 336])}
        np.testing.assert_array_equal(m.separate(other, offer, 0, last), s)

    def test_probability_leader_is_independent_of_expected_return(self):
        top = m.by_probability(self.actual, self.pred)
        np.testing.assert_array_equal(top, [0, 1, 1, 1])

    def test_zero_case(self):
        r = m.Score().report()
        self.assertEqual(r["n"], 0)
        self.assertIsNone(r["early_rate"])
        self.assertIsNone(r["forecast_positive"])
        self.assertIsNone(r["mean_net"])

    def test_block_resampling_is_paired_and_deterministic(self):
        x = np.linspace(-0.02, 0.03, 52)
        r = m.paired(x, x - 0.01)
        self.assertAlmostEqual(r["difference"], 0.01)
        self.assertAlmostEqual(r["low"], 0.01)
        self.assertAlmostEqual(r["high"], 0.01)
        self.assertEqual(r, m.paired(x, x - 0.01))
        with self.assertRaises(ValueError):
            m.paired(x, x[1:])

"""Cash diagnostics and post-selection attribution are on separate populations."""

import unittest

import numpy as np

from research_launch_selection_replay import combine_rows, prior, scope


class Evidence(unittest.TestCase):
    def test_evidence_tracks_eligible_leaders_without_netting(self):
        from research_launch_selection_replay import trail

        x = {
            "tick": np.array([0, 0, 0]),
            "names": np.array(["X", "Y", "Z"]),
            "asset": np.arange(3),
        }
        a = {
            "top": np.array([True, True, False]),
            "rank": np.array([1, 2, 3]),
            "budget": np.full(3, 100.0),
            "gain": np.full(3, 0.04),
            "loss": np.full(3, 0.01),
            "up": np.ones(3, bool),
        }
        prior_rows = trail(52, x, a, np.array([0.04, -0.03, 10.0]))
        self.assertEqual([r["asset"] for r in prior_rows], ["X", "Y"])
        self.assertEqual([r["outcome"] for r in prior_rows], [4.0, -3.0])
        self.assertEqual(prior_rows[0]["loss"], 1.0)
        self.assertEqual(prior_rows[0]["regime"], "up")

    def test_prior_never_opens_current_or_last_week(self):
        opened = []

        def access(w):
            opened.append(w)
            return np.ones((2, 5))

        cache = {}
        a = prior(cache, access, 52)
        b = prior(cache, access, 53)
        self.assertEqual(opened, list(range(25, 52)))
        self.assertEqual(a["up"]["n"], 26)
        self.assertEqual(b["pooled"]["n"], 52)

    def test_zero_unselected_and_different_bases(self):
        a = scope(
            np.array([False, False]),
            np.zeros(2),
            np.zeros(2),
            np.zeros(2),
            np.zeros(2),
            np.zeros(2),
            np.zeros(2),
        )
        self.assertEqual(a["n"], 0)
        self.assertIsNone(a["mae"])
        b = scope(
            np.array([True, False]),
            np.array([50.0, 0.0]),
            np.array([0.02, 0.01]),
            np.array([0.01, -0.01]),
            np.array([3.0, 0.0]),
            np.array([0.0, 1.0]),
            np.array([0.2, 0.5]),
        )
        self.assertEqual(b["forecast"], 0.5)
        self.assertEqual(b["raw"], 1.0)
        self.assertEqual(b["settled"], 3.0)
        self.assertEqual(b["mae"], 2.5)
        self.assertEqual(b["raw_mae"], 2.0)
        self.assertEqual(b["observed_win"], 1.0)
        self.assertEqual(b["early"], 0.0)
        self.assertEqual(combine_rows([a, b]), b)

    def test_summary_uses_weights_instead_of_averaging_means(self):
        use = np.array([True, True])
        a = scope(
            use, np.ones(2), np.ones(2), np.ones(2), np.ones(2), np.ones(2), np.ones(2)
        )
        b = scope(
            ~np.array([True, False]),
            np.ones(2),
            np.ones(2),
            np.ones(2),
            np.zeros(2),
            np.zeros(2),
            np.zeros(2),
        )
        result = combine_rows([a, b])
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["observed_win"], 2 / 3)
        self.assertAlmostEqual(result["mae"], 1 / 3)
        self.assertAlmostEqual(result["early"], 2 / 3)

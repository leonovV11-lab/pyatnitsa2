import unittest
from unittest.mock import patch

import numpy as np

import research_launch_capture_fit as mod
from research_launch_horizon_model import window


def history(w):
    return {
        j: (
            j,
            np.array([[j], [j], [j]]),
            np.array([False, True, True]),
            np.array([0, 0.10, -0.04]),
            np.array([0, -0.01, 0.02]),
            np.full(3, 1 / 3),
        )
        for j in window(w)
    }


class DenseHistory(unittest.TestCase):
    def test_no_nearby_or_unregistered_week(self):
        h = history(52)
        t = np.array([[1.0]])
        for malformed in [
            {**h, 51: h[50]},
            {**h, 49: h[50]},
            dict(list(h.items())[1:]),
        ]:
            with self.assertRaises(ValueError):
                mod.score(52, malformed, t)
        with self.assertRaises(ValueError):
            mod.score(51, history(51), t)

    def test_new_and_old_targets_have_exact_same_fill_model(self):
        calls = []

        def predictor(a, y, weights, t, binary):
            calls.append((a.min(), a.max(), len(y), binary))
            return np.full(len(t), np.average(y, weights=weights))

        for w in [52, 100, -105]:
            calls.clear()
            with patch.object(mod, "tree", predictor):
                out = mod.score(w, history(w), np.array([[999.0]]))
            self.assertEqual(len(calls), 7)
            self.assertEqual(
                calls[0], (window(w).start, w - 2, len(window(w)) * 3, True)
            )
            self.assertEqual(out["dense"][0, 0], out["capture"][0, 0])
            self.assertAlmostEqual(out["dense"][0, 5], 0.02)
            self.assertAlmostEqual(out["capture"][0, 5], 1 / 300)

    def test_invalid_outcome_cannot_substitute_for_skipped_purchase(self):
        h = history(-105)
        h[-107][4][0] = 0.05
        with self.assertRaises(ValueError):
            mod.score(-105, h, np.array([[1.0]]))

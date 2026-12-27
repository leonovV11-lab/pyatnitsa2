import unittest

import numpy as np

from research_launch_cash_model import (
    LABELS,
    design,
    fit,
    history,
    rank_cash,
    schema,
    targets,
    weighted_ridge,
)
from research_launch_panel import COLUMNS


def observations(n=80):
    rng = np.random.default_rng(992)
    obs = {
        "features": rng.normal(size=(n, len(COLUMNS))),
        "tick": np.repeat([0, 48], n // 2),
        "asset": np.tile(np.arange(n // 2), 2),
        "turnover": rng.uniform(20000, 200000, n),
    }
    pred = rng.uniform(0, 0.9, size=(n, 4))
    pred[:, 2:] *= 0.01
    return obs, pred, rng.normal(size=(42, 12))


class Meta(unittest.TestCase):
    def test_window_and_embargo(self):
        self.assertEqual(list(history(0)), [-5, -4, -3, -2])
        self.assertEqual(list(history(103)), list(range(76, 102)))
        self.assertEqual(len(history(52)), 26)
        with self.assertRaises(ValueError):
            history(104)

    def test_no_future_prediction_or_outcome_in_feature(self):
        obs, p, z = observations()
        a = design(obs, p, z)
        obs["early"] = np.ones(80, bool)
        obs["net"] = np.ones(80)
        z[1:] *= 42.0
        p[40:, 2:] *= -2
        b = design(obs, p, z)
        np.testing.assert_array_equal(a["market"][0], b["market"][0])
        np.testing.assert_array_equal(a["local"][:40], b["local"][:40])
        self.assertEqual(a["local"].shape[1], len(schema(True)["local"]))
        self.assertEqual(a["market"].shape[1], len(schema(True)["market"]))
        for at in [slice(0, 40), slice(40, 80)]:
            np.testing.assert_allclose(a["local"][at].mean(axis=0), 0.0, atol=1e-12)
            self.assertAlmostEqual(a["weight"][at].sum(), 1.0)
        c = design(obs, p, None)
        self.assertLess(c["market"].shape[1], a["market"].shape[1])
        self.assertLess(c["local"].shape[1], a["local"].shape[1])

    def test_training_labels_keep_writeoff_and_missed_orders(self):
        rows = {
            "eligible": np.array([1, 1, 0, 1], bool),
            "net": np.array([-1.0, 0.0, -0.25, 0.30]),
            "early": np.array([0, 1, 1, 0], bool),
            "entry": np.array([1, -1, 1, 1]),
            "why": np.array([6, 1, 2, 3]),
        }
        y = targets(rows)
        np.testing.assert_array_equal(y[:, LABELS.index("net")], [-1.0, 0.0, 0.30])
        np.testing.assert_array_equal(y[:, LABELS.index("filled")], [1.0, 0.0, 1.0])
        np.testing.assert_array_equal(y[:, LABELS.index("positive")], [0.0, 0.0, 1.0])
        rows["net"][1] = 0.2
        with self.assertRaises(ValueError):
            targets(rows)

    def test_ridge_gives_equal_weight_to_moments(self):
        x = np.array([[1.0, np.nan], [2.0, 8.0]])
        y = np.array([[0.1], [0.6]])
        ix = [0, 0, 0, 1]
        a = weighted_ridge(x, y, np.ones(2), x)
        b = weighted_ridge(x[ix], y[ix], np.array([1 / 3, 1 / 3, 1 / 3, 1.0]), x)
        np.testing.assert_allclose(a, b, atol=1e-13)
        with self.assertRaises(ValueError):
            weighted_ridge(x, y, np.array([1.0, -1.0]), x)

    def test_affordability_changes_money_ranking_before_execution(self):
        r = {
            "asset": np.array([0, 1, 2, 3]),
            "tick": np.array([0, 0, 0, 0]),
            "turnover": np.array([20000.0, 100000.0, 100000.0, 50000.0]),
        }
        score = np.array([0.025, 0.012, 0.012, -0.02])
        a = rank_cash(r, score, "full")
        np.testing.assert_array_equal(a["rank"], [3, 1, 2, 4])
        np.testing.assert_array_equal(a["approved"], [1, 1, 1, 0])
        np.testing.assert_array_equal(
            rank_cash(r, score, "percent")["rank"], [1, 2, 3, 4]
        )
        self.assertTrue(rank_cash(r, score, "ungated")["approved"].all())

    def test_heldout_and_missing_inputs(self):
        obs, p, z = observations()
        z[0] = np.nan
        d = design(obs, p, z)
        y = np.tile([-0.01, 0.2, 0.4, 0.1, 0.1], (80, 1))
        pairs = {k: (d, y) for k in history(0)}
        f = fit(0, pairs, d)
        np.testing.assert_allclose(f["net"], -0.01)
        self.assertTrue((f["positive"] <= f["filled"]).all())
        np.testing.assert_allclose(f["positive_if_filled"], 0.5)
        with self.assertRaises(ValueError):
            fit(0, {**pairs, -1: (d, y)}, d)

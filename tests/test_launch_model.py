"""Training, score generation and ex-ante corrections use separate clocks."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

import research_launch_model as m
from research_launch_panel import COLUMNS


def row(n=10, batches=2):
    rng = np.random.default_rng(11)
    total = n * batches
    return {
        "tick": np.repeat(np.arange(batches) * 48, n),
        "turnover": np.arange(total) + 1000,
        "asset": np.tile(np.arange(n), batches),
        "features": rng.normal(size=(total, len(COLUMNS))),
        "eligible": np.ones(total, bool),
        "net": np.arange(total) / 1000 - 0.03,
        "change24": np.full(total, 0.07),
        "early": np.arange(total) % 5 == 3,
    }


def mock_heads(obs):
    n = len(obs["tick"])
    return np.column_stack(
        (
            np.linspace(0.01, 0.3, n),
            np.full(n, 0.3),
            np.linspace(0.01, 0.02, n),
            np.linspace(-0.03, 0.03, n),
        )
    )


class TrainingTest(unittest.TestCase):
    def test_unseen_week_and_neighbors(self):
        self.assertEqual(list(m.training(-5)), list(range(-16, -6)))
        self.assertEqual(list(m.training(51)), list(range(24, 50)))
        self.assertEqual(list(m.validation(51)), [46, 47, 48, 49])
        with self.assertRaises(ValueError):
            m.training(-6)
        with self.assertRaises(ValueError):
            m.transform(row(), mock_heads(row()), {0: row()}, 1)

    def test_additional_weeks_keep_the_full_embargo(self):
        self.assertEqual(list(m.training(100)), list(range(73, 99)))
        self.assertEqual(list(m.training(102)), list(range(75, 101)))
        self.assertEqual(list(m.validation(102)), [97, 98, 99, 100])
        self.assertRaises(ValueError, m.training, 103)
        self.assertRaises(ValueError, m.validation, 103)

    def test_training_weights_and_clipping(self):
        a = row(2, 1)
        b = row(10, 1)
        a["net"] = np.array([-0.8, 1.0])
        x, y, weights = m.examples([a, b])
        self.assertEqual(x.shape[1], len(COLUMNS))
        self.assertAlmostEqual(weights[:2].sum(), weights[2:].sum(), places=5)
        np.testing.assert_allclose(y[:2, 2], [-0.10, 0.15])
        self.assertAlmostEqual(float(y[:2, 3].sum()), 0, places=6)
        np.testing.assert_array_equal(y[:2, 1], [0, 1])
        self.assertAlmostEqual(weights.mean(), 1.0, places=6)

    def test_forecast_selection_is_blind_to_test_labels(self):
        a = row()
        heads = mock_heads(a)
        raw = m.combine(a, heads)
        self.assertEqual(raw["top"].sum(), 2)
        self.assertEqual(raw["rank"][9], 1)
        self.assertEqual(raw["rank"][19], 1)
        hist = {w: m.assessment(a, raw) for w in m.validation(30)}
        fit = m.transform(a, heads, hist, 30)
        b = {k: v for k, v in a.items() if k not in ("early", "net", "change24")}
        self.assertTrue((fit["shift"] < 0).all())
        self.assertTrue((fit["q10"] == 0.07).all())
        self.assertTrue((fit["p_up"] == 1).all())
        for k, v in m.transform(b, heads, hist, 30).items():
            np.testing.assert_array_equal(fit[k], v)

    def test_no_positive_error_correction_or_unordered_ties(self):
        a = row(15, 3)
        a["net"][:] = 0.12
        a["asset"] = a["asset"][::-1].copy()
        heads = np.full((45, 4), 0.25)
        heads[:, 2:] = -0.001
        cal = {w: m.assessment(a, m.combine(a, heads)) for w in m.validation(0)}
        result = m.transform(a, heads, cal, 0)
        self.assertFalse(result["approved"].any())
        self.assertFalse(result["shift"].any())
        np.testing.assert_array_equal(a["asset"][result["rank"] == 1], 0)
        self.assertEqual(result["top"].sum(), 6)

    def test_placebo_keeps_time_and_aggregate_flow(self):
        a = row(9)
        f = m.swap(a)
        c = len(m.BASE) + len(m.FLOW)
        np.testing.assert_array_equal(f[:, :c], a["features"][:, :c])
        np.testing.assert_array_equal(
            f[:9, c:], np.roll(a["features"][:9, c:], 1, axis=0)
        )
        np.testing.assert_array_equal(
            f[9:, c:], np.roll(a["features"][9:, c:], 1, axis=0)
        )

    def test_predictor_rejects_untrusted_numbers(self):
        a = row()
        heads = mock_heads(a)
        heads[2, 1] = np.inf
        with self.assertRaises(ValueError):
            m.combine(a, heads)

    @unittest.skipUnless(
        importlib.util.find_spec("lightgbm"), "Research-only model library"
    )
    def test_small_repeatable_fit(self):
        train = [row(40, 20), row(31, 19)]
        fit1 = m.predict(train, row())
        fit2 = m.predict(train, row())
        self.assertEqual(set(fit1), set(m.ARMS))
        for name in fit1:
            self.assertEqual(fit1[name].shape, (20, 4))
            np.testing.assert_array_equal(fit1[name], fit2[name])

    def test_week_identity_for_forecasts(self):
        with tempfile.TemporaryDirectory() as d:
            a = row()
            heads = mock_heads(a)
            outputs = {k: heads for k in m.ARMS}
            resultdir = Path(d)
            m.store_raw(resultdir, 5, a, outputs)
            expected = m.load_raw(resultdir, 5, a)
            self.assertEqual(set(expected), set(outputs))
            a["asset"][0] = 100
            with self.assertRaises(ValueError):
                m.load_raw(resultdir, 5, a)

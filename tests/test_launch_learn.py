import unittest
from unittest.mock import patch

import numpy as np

import research_launch_learn as learn
from research_launch_model import training


def sample(w):
    n = 9
    ticks = np.array([0] * 4 + [48] * 5, dtype=np.int16)
    data = {
        "tick": ticks,
        "asset": np.r_[np.arange(4), np.arange(5)],
        "features": np.arange(35 * n).reshape(n, 35) + w,
        "turnover": np.full(n, 100.0),
        "net": np.arange(-4, 5) / 100.0,
        "early": np.arange(n) % 2 == 0,
        "change24": np.arange(9) / 200.0,
    }
    values = {"week": np.asarray(w), "keys": np.asarray(learn.identity(data))}
    for k in learn.MARKET:
        values[k] = np.full((42, 1), w, dtype=float)
    for k in ("mentions", "pay", "delay_mentions", "delay_pay"):
        values[k] = np.full((n, 1), w, dtype=float)
    return data, values


class LearnTests(unittest.TestCase):
    def test_reduce_repeated_common_target_to_one_row(self):
        x, z = sample(0)
        source = learn.aggregate(x)
        np.testing.assert_equal(source[0], [0, 1])
        np.testing.assert_allclose(source[1], [[0.5, 0, -0.025], [0.6, 0.8, 0.02]])
        self.assertEqual(learn.market(z, "all").shape, (42, 5))
        self.assertEqual(learn.market(z, "tape").shape, (42, 1))

    def test_ridge_fit_uses_only_past_and_handles_new_missingness(self):
        x = np.array([[0.0, np.nan, 1], [2.0, np.nan, 1]])
        y = np.array([[-0.5], [1.5]])
        test = np.array([[2.0, 10, 1], [60.0, 20, 1]])
        # centered data [-1,+1] with penalty = n
        np.testing.assert_allclose(learn.ridge(x, y, test), [[1.0], [3.0]])
        test[1, 0] = -1e6
        self.assertAlmostEqual(float(learn.ridge(x, y, test)[0, 0]), 1.0)
        with self.assertRaises(ValueError):
            learn.ridge(x, y, np.array([[np.inf, 0, 0]]))
        with self.assertRaises(ValueError):
            learn.ridge(x, y[:1], test)

    def test_cross_section_centered_before_common_component(self):
        x, _ = sample(0)
        raw = np.repeat(np.array([[0.6, 0.25, 0.02]]), 9, axis=0)
        raw[0, 2] += 0.08
        common = np.array([[0.2, 0.4, -0.01], [0.6, 0.3, 0.01]])
        h = learn.attach(x, raw, common)
        np.testing.assert_allclose(h[:4, 0], [0.2] * 4)
        np.testing.assert_allclose(h[4:, 1], [0.3] * 5)
        np.testing.assert_allclose(
            h[:, 2], [0.05, -0.03, -0.03, -0.03, 0.01, 0.01, 0.01, 0.01, 0.01]
        )
        np.testing.assert_allclose(
            h[:, 3], [0.06, -0.02, -0.02, -0.02, 0, 0, 0, 0, 0], atol=1e-13
        )
        np.testing.assert_allclose(learn.combine(x, h)["estimate"], h[:, 2])

    def test_switches_remove_information_from_both_stages(self):
        x, z = sample(1)
        z["pay"][:] = 4
        z["mentions"][:] = 7
        z["news"][:] = 8
        z["macro"][:] = 12
        for arm, forbidden in (
            ("no_news", 7),
            ("no_rates", 4),
            ("delay", 4),
            ("tape", 4),
        ):
            self.assertFalse((learn.instrument(x, z, arm)[:, 35:] == forbidden).any())
        self.assertNotIn(8, learn.market(z, "no_news"))
        self.assertNotIn(12, learn.market(z, "no_macro"))
        self.assertEqual(learn.instrument(x, z, "all").shape, (9, 37))
        self.assertEqual(learn.instrument(x, z, "tape").shape, (9, 35))
        self.assertEqual(len({learn.asset_columns(k) for k in learn.MODELS}), 5)
        self.assertRaises(ValueError, learn.market, z, "select_on_test")

    def test_read_only_fit_and_shadow_embargo(self):
        hist = {w: sample(w) for w in training(0)}
        obs, z = sample(0)

        def fake(x, y, weight, test):
            self.assertAlmostEqual(weight.mean(), 1.0)
            self.assertEqual(y.shape[1], 3)
            return test[:, :3].copy() / 1000

        with patch.object(learn, "trees", side_effect=fake) as mock:
            current = {k: obs[k] for k in ("tick", "asset", "features", "turnover")}
            a = learn.fit(0, hist, current, z)
            self.assertEqual(mock.call_count, 5)
            b = learn.fit(0, hist, obs, z)
            for k in a:
                np.testing.assert_equal(a[k], b[k])
            self.assertNotIn(-1, hist)
            hist[-1] = sample(-1)
            self.assertRaises(ValueError, learn.fit, 0, hist, obs, z)
            hist.pop(-1)
            obs["features"][0, 0] += 1
            self.assertRaises(ValueError, learn.fit, 0, hist, obs, z)

    def test_bad_order_or_later_prediction_cannot_change_earlier_row(self):
        obs, _z = sample(0)
        raw = np.repeat(np.array([[0.8, 0.3, 0.05]]), 9, axis=0)
        common = np.full((2, 3), 0.4)
        x = learn.attach(obs, raw, common)
        raw[-1, :] += 20
        common[1, :] -= 20
        y = learn.attach(obs, raw, common)
        np.testing.assert_equal(x[:4], y[:4])
        self.assertTrue(((0 <= y[:, :2]) & (y[:, :2] <= 1)).all())
        obs["tick"][0] = 48
        self.assertRaises(ValueError, learn.aggregate, obs)

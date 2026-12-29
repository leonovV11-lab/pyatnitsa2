import unittest
from unittest.mock import patch

import numpy as np

import research_launch_payoff as m


def example(w):
    x = {
        "week": w,
        "parent": np.array("p"),
        "select": np.ones(4, bool),
        "tick": np.array([0, 0, 0, 288]),
        "asset": np.array([0, 1, 2, 0]),
        "features": np.zeros((4, 3)),
        "momentum": np.zeros((4, 5)),
        "background": np.zeros((4, 2)),
        "net": np.array([0.0, 0.25, -0.08, -0.1]),
    }
    c = {"week": w, "keys": np.array("p"), "spot": np.zeros((42, 2))}
    d = {"entry_cap": np.array([0.0, 1.0, 1.0, 1.0]), "net": x["net"]}
    return x, c, d


class Payoff(unittest.TestCase):
    def test_expectation_is_of_all_attempts_and_not_double_charged(self):
        x = m.combine(
            np.array(
                [[0.5, 0.8, 0.12, 0.07], [0.0, 0.9, 0.2, 0.5], [1, 0.5, 0.01, 0.02]]
            )
        )
        np.testing.assert_allclose(x[:, 4], [0.4, 0.0, 0.5])
        np.testing.assert_allclose(x[:, 5], [0.041, 0.0, -0.005])
        with self.assertRaises(ValueError):
            m.combine(np.array([[0.6, 0.8, 0.1, np.nan]]))

    def test_disjoint_earlier_calendar(self):
        self.assertEqual(list(m.window(-43)), list(range(-59, -44)))
        self.assertEqual(list(m.window(-32)), list(range(-59, -33)))
        with self.assertRaises(ValueError):
            m.window(-31)
        with self.assertRaises(ValueError):
            m.window(-1)

    def test_weighting_and_masks(self):
        x, c, d = example(0)
        feat, observed, y, weight = m.batch(x, c, d)
        self.assertEqual(feat.shape, (4, 13))
        np.testing.assert_allclose(weight, [1 / 3, 1 / 3, 1 / 3, 1])
        np.testing.assert_array_equal(observed, [False, True, True, True])
        np.testing.assert_allclose(y, [0.0, 0.25, -0.08, -0.1])
        d["net"][0] = 0.3
        with self.assertRaises(ValueError):
            m.batch(x, c, d)

    def test_future_outcomes_and_unfinished_week_are_excluded(self):
        calls = []

        def stub(x, y, w, test, binary):
            calls.append((len(y), binary))
            return np.full(len(test), np.average(y, weights=w))

        hist = {j: example(j) for j in m.window(0)}
        x, c, _ = example(0)
        del x["net"]
        with patch.object(m, "tree", side_effect=stub):
            p = m.predict(0, hist, x, c)
            self.assertEqual(calls, [(60, True), (45, True), (15, False), (30, False)])
            np.testing.assert_allclose(p[0, :4], [5 / 6, 0.2, 0.25, 0.095])
            hist[-1] = example(-1)
            with self.assertRaises(ValueError):
                m.predict(0, hist, x, c)

    def test_never_invents_missing_signs(self):
        a = np.ones((3, 2))
        np.testing.assert_array_equal(
            m.tree(a, np.ones(3), np.ones(3), a, True), np.ones(3)
        )
        with self.assertRaises(ValueError):
            m.tree(a[:0], np.ones(0), np.ones(0), a, False)

"""Check the two simultaneous fits against direct enumeration of historical pairs."""

import unittest
from dataclasses import replace
from itertools import combinations

import numpy as np
from test_research_options_data import market

from research_experts_data import WARM
from research_pairwise_data import WEEK
from research_pairwise_model import (
    PERIOD,
    VIEW,
    choose,
    features,
    fit,
    observe,
    ranks,
    shuffle,
)


class Model(unittest.TestCase):
    def setUp(self):
        self.p = market(n=12, weeks=2)
        self.v = features(self.p, 0)

    def test_tied_ranks_and_past_only_features(self):
        np.testing.assert_array_equal(
            ranks(np.array([1.0, 2.0, 2.0, 2.0, 3.0])), [-1.0, 0.0, 0.0, 0.0, 1.0]
        )
        np.testing.assert_array_equal(ranks(np.array([2.0])), [0.0])
        x = self.p.x.copy()
        x[WARM:, :, :6] *= 0.3
        x[WARM:, :, 7] *= 0.3
        other = features(replace(self.p, x=x), 0)
        self.assertEqual(self.v.x.shape, (12, VIEW))
        np.testing.assert_array_equal(self.v.x, other.x)
        self.assertLessEqual(np.abs(self.v.x).max(), 1.0)
        with self.assertRaises(ValueError):
            features(self.p, -1)

    def test_shuffling_stays_within_turnover_groups(self):
        maps = shuffle(self.v, 99)
        np.testing.assert_equal(maps[0], np.arange(12))
        self.assertEqual(maps.shape, (100, 12))
        self.assertGreater(len(np.unique(maps, axis=0)), 80)
        for group in np.array_split(np.argsort(self.v.liquidity, kind="stable"), 4):
            for row in maps:
                self.assertEqual(set(row[group]), set(group))

    def test_raw_pairwise_squared_error_and_absolute_returns(self):
        y = np.linspace(-0.9, 0.25, 12)
        z = observe(self.v, y, 2)
        self.assertEqual(z.pairs, 66)
        for j, perm in enumerate(shuffle(self.v, 2)):
            value = y[perm]
            x = self.v.x
            dx = []
            dy = []
            for a, b in combinations(range(12), 2):
                dx.append(x[a] - x[b])
                delta = value[a] - value[b]
                dy.append(np.sign(delta) * np.sqrt(abs(delta)))
            dx = np.array(dx)
            np.testing.assert_allclose(z.gram[0], dx.T @ dx / len(dx), atol=1.0e-12)
            np.testing.assert_allclose(
                z.rhs[0, :, j], dx.T @ dy / len(dx), atol=1.0e-12
            )
            np.testing.assert_allclose(z.gram[1], x.T @ x / 12, atol=1.0e-12)
            np.testing.assert_allclose(z.rhs[1, :, j], x.T @ value / 12, atol=1.0e-12)
        with self.assertRaises(ValueError):
            observe(self.v, y * 2, 2)
        with self.assertRaises(ValueError):
            observe(self.v, y[:-1], 2)

    def test_reject_future_week_and_compare_cash_before_ranking(self):
        z = observe(self.v, np.zeros(12), 0)
        rows = [
            replace(z, stamp=self.v.stamp - WEEK * (PERIOD - i)) for i in range(PERIOD)
        ]
        f = fit(rows, self.v.stamp)
        self.assertEqual(f.shape, (2, VIEW, 1))
        self.assertFalse(f.any())
        with self.assertRaises(ValueError):
            fit(rows[1:] + [z], self.v.stamp)
        with self.assertRaises(ValueError):
            fit(rows[:-1], self.v.stamp)
        a = np.arange(12, dtype=float)
        b = a * 0.0 + 0.0035
        b[0] = 0.2
        b[4] = 0.004
        chosen = choose(self.v, a, b, "primary")
        self.assertEqual(tuple(chosen), (4, 0))
        self.assertEqual(tuple(choose(self.v, a, b, "always")), (11, 10, 9, 8))
        self.assertEqual(tuple(choose(self.v, a, b, "absolute")), (0, 4))
        with self.assertRaises(ValueError):
            choose(self.v, a, b, "future")

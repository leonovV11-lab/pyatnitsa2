"""One capital budget, including cash, in every combination."""

import unittest
from itertools import combinations

import numpy as np
from test_research_relay_data import fixture

from research_relay_grid import STRIDE, Choices, Rule, choose, measure
from research_relay_mix import (
    Bundle,
    build_pool,
    combine,
    order_map,
    plans,
    rank,
    split_paths,
    stats,
    training_ids,
)


class MixTest(unittest.TestCase):
    def test_same_week_budget(self):
        initial = np.array([[1.1, 1.0, 1.0], [0.9, 1.2, 1.0], [1.0, 1.0, 0.8]])
        state = np.array([[1, 0, 1], [0, 0, 1]], bool)
        two = np.array([[0, 1], [1, 0]])
        np.testing.assert_allclose(combine("equal", two, initial, state)[0], [1.0, 1.1, 1.0])
        np.testing.assert_allclose(combine("tilt", two, initial, state)[0], [1.05, 1.05, 1.0])
        np.testing.assert_allclose(combine("btc", two, initial, state)[0], [1.1, 1.2, 1.0])
        np.testing.assert_allclose(combine("breadth", two, initial, state)[1], [1.1, 1.0, 1.0])
        triple = np.array([[0, 1, 2]])
        np.testing.assert_allclose(
            combine("equal", triple, initial, state), [[1.0, 1.0 + 0.2 / 3, 1.0 - 0.2 / 3]]
        )

    def test_combinations_count(self):
        n = 7
        all_sets = [(mode, row.tolist()) for mode, group in plans(n, 5) for row in group]
        pairs = len(list(combinations(range(n), 2)))
        self.assertEqual(len(all_sets), pairs * 7 + 35)
        self.assertEqual(len({(m, tuple(row)) for m, row in all_sets}), len(all_sets))

    def test_bundle_rejects_repeated_members(self):
        with self.assertRaises(ValueError):
            Bundle("equal", (1, 1, 3))
        with self.assertRaises(ValueError):
            Bundle("btc", (1, 2, 3))
        with self.assertRaises(ValueError):
            Bundle("bad", (5,))
        x = Bundle("tilt", (1, 2))
        self.assertEqual(x.fractions(True, True), (3, 1))
        self.assertEqual(Bundle("btc", (1, 2)).fractions(False, True), (0, 1))

    def test_score_index_of_subsample(self):
        p = fixture(4)
        ids = np.array([Rule(0, 0, 4417).code, Rule(35, 0, 0).code])
        z = choose([p], np.array([4417, 0]))
        b, s, active = split_paths(ids, z, [p])
        self.assertEqual(b.shape, (2, 4))
        self.assertGreater(active.sum(), 0)
        self.assertEqual(set(order_map(z, ids)), set(ids))
        self.assertFalse(np.array_equal(b, s))
        with self.assertRaises(ValueError):
            order_map(z, np.array([2]))

    def test_no_double_counting_or_stress_loss(self):
        g = np.full((5, 156), 1.01)
        g[2, 0] = 0
        m = measure(g, g)
        ids = np.array([1, 1, 2, 3, 4])
        from research_relay_grid import FIELDS

        a = np.zeros(5, dtype=FIELDS)
        if m.dtype.names is None:
            self.fail("Expected a structured array of performance metrics")
        for k in m.dtype.names:
            a[k] = m[k]
        a["active"] = 156
        a["min_active"] = 52
        a["digest"] = np.array([bytes([int(k)]) * 16 for k in ids], dtype="V16")
        idx = training_ids(a)
        np.testing.assert_array_equal(idx, [0, 3, 4])
        self.assertGreater(rank(a, 156, a["active"] >= 30)[0][0], rank(a, 156, a["active"] >= 30)[0][2])
        self.assertEqual(stats(a, 156)["positive"], 4)
        self.assertEqual(len(build_pool(a, idx, 156, 3)), 3)

    def test_annual_boundary(self):
        from dataclasses import replace

        p = fixture(3)
        p2 = replace(p, first=p.first + 3 * 604800)
        s = Choices(np.ones((1, 6, STRIDE), np.uint8), np.ones((10, 6, STRIDE), bool), np.arange(1))
        b, _, _ = split_paths(np.array([0]), s, [p, p2])
        np.testing.assert_allclose(b[0, :3], b[0, 3:])

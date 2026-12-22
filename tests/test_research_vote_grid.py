"""Verify exhaustive voting, cash weeks, joint blocked resampling and exact scores."""

import unittest
from itertools import product

import numpy as np

from research_vote_grid import (
    ballots,
    choose_path,
    describe,
    permits,
    reorder,
    scan,
    utility,
)


class Grid(unittest.TestCase):
    def test_population_and_uniqueness(self):
        g = ballots()
        self.assertEqual(g.shape, (1175040, 3))
        self.assertTrue(np.all(np.diff(g // 12, axis=1) > 0))
        self.assertEqual(
            np.unique(g.astype("int64") @ np.array([204**2, 204, 1])).size, len(g)
        )
        self.assertEqual(len(describe(g[8])), 3)

    def test_conditions_and_inverted_twin_are_majorities_only_if_ready(self):
        bits = np.zeros((8, 204), bool)
        bits[:, [0, 12, 24]] = np.array(list(product([0, 1], repeat=3)))
        bits[:, [1, 13, 25]] = ~bits[:, [0, 12, 24]]
        ready = np.array([True] * 7 + [False])
        mask = permits(bits, ready, np.array([[0, 12, 24], [1, 13, 25]]))
        np.testing.assert_array_equal(mask[0], [0, 0, 0, 1, 0, 1, 1, 0])
        np.testing.assert_array_equal(mask.sum(0), ready)
        for g in ([[0, 0, 12]], [[0, 12, 204]], [[-1, 12, 20]], [[0, 13, 12]]):
            with self.assertRaises(ValueError):
                permits(bits, ready, np.array(g))

    def test_permutations_preserve_all_four_weeks_in_every_block(self):
        a = reorder()
        self.assertEqual(a.shape, (100, 208))
        np.testing.assert_array_equal(a[0], np.arange(208))
        self.assertEqual(len(np.unique(a, axis=0)), 100)
        self.assertTrue(np.all(np.diff(a.reshape(100, 52, 4), axis=2) == 1))
        self.assertTrue(np.all(np.sort(a, axis=1) == np.arange(208)))

    def test_score_uses_worst_cost_case_and_both_hits(self):
        r = np.array([[0.25, 0.04, -0.04, 0.05, -1], [0.12, 0.08, -0.01, 0.07, -0.15]])
        ok = np.array([[1, 0, 0, 0, 0], [1, 1, 0, 1, 0]], bool)
        np.testing.assert_array_equal(
            utility(r, ok), [11000, 4000, -5000, 5000, -125000]
        )
        with self.assertRaises(ValueError):
            utility(r * 2, ok)

    def test_exhaustive_search_compared_to_slow_blocked_search_and_first_tie(self):
        rng = np.random.default_rng(349)
        bits = rng.integers(2, size=(208, 204)).astype(bool)
        ready = rng.random(208) > 0.08
        pay = rng.integers(-6500, 7500, size=(3, 208))
        pay[-1] = 0
        rules = ballots()[::4931]
        orders = reorder()[:12]
        answers = scan(bits, ready, pay, orders, rules, chunk=32)
        m = np.stack([ready & (bits[:, g].sum(1) >= 2) for g in rules])
        valid = (m.sum(1) >= 52) & (m.reshape(len(m), 4, 52).sum(2).min(1) >= 8)
        m[~valid] = False
        sc = np.stack([np.stack([m.astype(int) @ y[ix] for y in pay]) for ix in orders])
        sc[:, :, ~valid] = -(10**12)
        self.assertEqual(answers["eligible"], int(valid.sum()))
        self.assertEqual(answers["distinct"], len({row.tobytes() for row in m[valid]}))
        np.testing.assert_array_equal(answers["score"], sc.max(2))
        np.testing.assert_array_equal(answers["index"], sc.argmax(2))
        self.assertEqual(answers["tail"][2], 1.0)
        self.assertEqual(answers, scan(bits, ready, pay, orders, rules, chunk=75))

    def test_counts_all_history_patterns_separately_from_valid_patterns(self):
        bits = np.zeros((208, 204), bool)
        bits[:, [0, 12, 24]] = True
        a = scan(
            bits,
            np.ones(208, bool),
            np.zeros((3, 208), int),
            reorder()[:1],
            np.array([[0, 12, 24], [0, 12, 26], [4, 14, 26]]),
        )
        self.assertEqual((a["eligible"], a["distinct"], a["distinct_all"]), (2, 1, 2))

    def test_malformed_orders_and_empty_are_rejected(self):
        b = np.ones((208, 204), bool)
        r = np.zeros(208, bool)
        y = np.zeros((3, 208), int)
        g = np.array([[0, 12, 24]])
        with self.assertRaises(ValueError):
            scan(b, r, y, reorder(), g)
        r[:] = True
        with self.assertRaises(ValueError):
            scan(b, r, y, reorder() * 0, g)
        with self.assertRaises(ValueError):
            scan(b, r, y.astype(float), reorder(), g)

    def test_portfolio_choices_are_exclusive_and_abstention_is_cash(self):
        active = np.array([[1, 1, 0, 1], [1, 0, 0, 1], [0, 0, 0, 1]], bool)
        p = choose_path(active, [1, 2, 0])
        self.assertEqual(p.shape, (10, 4))
        np.testing.assert_array_equal(p[0], [0, 0, -1, 0])
        np.testing.assert_array_equal(p[3], [0, 0, -1, 0])
        np.testing.assert_array_equal(p[-1], [1, -1, -1, 1])
        self.assertTrue(np.all(p[:, 2] == -1))
        with self.assertRaises(ValueError):
            choose_path(active, [1, 1, 0])

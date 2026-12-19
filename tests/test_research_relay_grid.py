"""Small independent checks for the exhaustive screen."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_relay_data import fixture

from research_relay_data import HISTORY, OPEN
from research_relay_features import SCORES
from research_relay_grid import (
    GRID,
    SCHEDULES,
    STRIDE,
    Choices,
    Rule,
    batch_paths,
    calendar,
    choose,
    fingerprints,
    lookup,
    measure,
    numbers,
    revenue,
)


class GridTest(unittest.TestCase):
    def test_rule_round_trip(self):
        self.assertEqual(GRID, 2211840)
        for i in [0, 1, 7191, GRID - 1]:
            r = Rule.decode(i)
            self.assertEqual(r.code, i)
            self.assertEqual(r.score, i % SCORES)
            self.assertIn("primary", r.describe())
        for i in (-1, GRID):
            with self.assertRaises(ValueError):
                Rule.decode(i)
        for s in SCHEDULES:
            stamps = calendar(s) * 6
            self.assertEqual(stamps[0], s.offset)
            self.assertLess(stamps[-1] + s.hold + 3, 168)
            self.assertTrue(np.all(np.diff(stamps) > s.hold + 3))

    def test_prices_and_delays(self):
        p = fixture()
        s = SCHEDULES[0]
        table = lookup([p], s)
        self.assertEqual(table.shape, (2, 2, len(calendar(s)), 6))
        self.assertTrue((table[:, :, :, 0] == 1).all())
        for j, (fee, impact, delay) in enumerate(((0.002, 0.0015, 1), (0.004, 0.003, 3))):
            a = p.x[HISTORY + delay, 1, OPEN]
            b = p.x[HISTORY + delay + s.hold, 1, OPEN]
            want = b / a * (1 - fee) * (1 - impact) / ((1 + fee) * (1 + impact))
            self.assertAlmostEqual(table[j, 0, 0, 2], want)

    def test_no_fill_and_no_exit(self):
        p = fixture()
        s = SCHEDULES[0]
        x = p.x.copy()
        x[HISTORY + 1, 0, :] = np.nan
        x[HISTORY + 1 + s.hold, 1, :] = np.nan
        t = lookup([replace(p, x=x)], s)
        self.assertTrue(np.isnan(t[0, 0, 0, 1]))
        self.assertEqual(t[0, 0, 0, 2], 0.0)
        self.assertAlmostEqual(
            revenue(1.0, 0.002, 0.0015), (1 - 0.002) * (1 - 0.0015) / ((1 + 0.002) * (1 + 0.0015))
        )

    def test_deduplicate_executed_paths_not_model_ids(self):
        f = np.zeros((3, 4, 2), np.uint8)
        f[0, :, 1] = 1
        f[1, :, 1] = 1
        f[2, 0, 0] = 1
        d = fingerprints(f, np.array([2, 4]), 12)
        self.assertEqual(d[0], d[1])
        self.assertNotEqual(d[0], d[2])
        self.assertNotEqual(d[0], fingerprints(f, np.array([2, 4]), 24)[0])
        b = np.concatenate((np.zeros((3, 4, 1), np.uint8), f), axis=2)
        np.testing.assert_array_equal(d, fingerprints(b, np.array([0, 2, 4]), 12))

    def test_vector_cash_and_slots(self):
        p = fixture()
        z = choose([p], np.array([0, 7, 3200]))
        self.assertEqual(z.picks.shape, (3, 2, STRIDE))
        s = SCHEDULES[2]
        ix = calendar(s)
        table = lookup([p], s)
        picked, b, st = batch_paths(z, table, ix, slice(None))
        self.assertEqual(picked.shape, (30, 2, len(ix)))
        for g in range(10):
            for r in range(3):
                for w in range(2):
                    for case, observed in enumerate((b, st)):
                        value = 1.0
                        for j, h in enumerate(ix):
                            symbol = z.picks[r, w, h] if z.gates[g, w, h] else 0
                            ratio = table[case, w, j, symbol]
                            if np.isfinite(ratio):
                                value *= ratio
                        self.assertAlmostEqual(value, observed[g * 3 + r, w])

    def test_no_hits_after_wipeout(self):
        a = np.array([[0.0, 1.15, 1.3, 1.2]])
        self.assertEqual(measure(a, a)["hits"][0], 0)
        p = fixture(4)
        slot = SCHEDULES[0]
        ix = calendar(slot)
        t = lookup([p], slot)
        t[0, 0, 1, 2] = 0.0
        z = Choices(np.full((1, 4, STRIDE), 2, np.uint8), np.ones((10, 4, STRIDE), bool), np.arange(1))
        fills, base, s = batch_paths(z, t, ix, slice(None))
        self.assertEqual(np.count_nonzero(fills[0]), 2)
        np.testing.assert_array_equal(base[0], [0.0, 1.0, 1.0, 1.0])
        self.assertTrue((s > 0).all())

    def test_mismatched_labels(self):
        from pathlib import Path

        from research_relay_grid import screen

        with self.assertRaises(ValueError):
            choose([fixture()], np.array([0]), -1)
        with self.assertRaises(ValueError):
            choose([fixture()], np.array([0, 0]))
        z = Choices(
            np.zeros((SCORES, 2, STRIDE), np.uint8), np.ones((10, 2, STRIDE), bool), np.arange(SCORES)[::-1]
        )
        with self.assertRaises(ValueError):
            screen([fixture()], z, Path("nonexistent/no-grid.npy"))

    def test_metrics_and_fees(self):
        a = np.array([[1.05, 1.0, 1.1, 0.9], [1.0, 1.0, 1.0, 1.0]])
        s = measure(a, a)
        self.assertEqual(s["hits"].tolist(), [2, 0])
        self.assertAlmostEqual(s["total"][0], 1.05 * 1.1 * 0.9 - 1)
        self.assertAlmostEqual(s["draw"][0], 0.1)
        self.assertAlmostEqual(s["adjusted"][0], -0.1)
        self.assertEqual(s["adjusted"][1], 0)
        self.assertEqual(numbers(3, 7, 10).tolist(), [3, 4, 5, 6])
        with self.assertRaises(ValueError):
            measure(-a, a)
        with self.assertRaises(ValueError):
            Choices(np.zeros((1, 1, 3), np.uint8), np.ones((10, 1, 3), bool), np.arange(1))

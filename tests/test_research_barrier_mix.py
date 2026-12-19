"""Only robust development paths can be combined. Shared budget fractions sum to one."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_barrier_data import fixture

from research_barrier_grid import Policy, joined, paths, schedules_table
from research_barrier_mix import Basket, build_pool, mix, rebuild
from research_relay_grid import FIELDS, measure


class MixTest(unittest.TestCase):
    def test_decode_rules_and_weights(self):
        for kind, n in (("bad", 2), ("btc", 1), ("single", 2), ("tilt", 3), ("equal", 4)):
            with self.assertRaises(ValueError):
                Basket(kind, tuple(range(n)))
        with self.assertRaises(ValueError):
            Basket("equal", (1, 1))
        self.assertEqual(Basket("btc", (0, 1)).fractions(True, False), (1, 0))
        self.assertEqual(Basket("breadth", (0, 1)).fractions(True, False), (0, 1))
        self.assertEqual(Basket("tilt", (0, 1)).fractions(False, False), (3, 1))
        b = Basket("equal", (1, 2, 3))
        self.assertEqual(Basket.decode(b.describe()), b)
        d = b.describe()
        d["members"][0]["period"] = 999
        with self.assertRaises(ValueError):
            Basket.decode(d)

    def test_rebuild_matches_individual_curves(self):
        p = fixture()
        z = joined([p])
        ids = np.asarray([Policy(1, i, i % 40).code for i in [3, 0, 1, 39, 75, 43]])
        b, s, a = rebuild(ids, z, [p])
        _, all_b, all_s = paths(schedules_table([p], 1), z.buys[:76])
        self.assertEqual(a.shape, b.shape)
        np.testing.assert_array_equal(b, all_b[ids % (1920 * 40)])
        np.testing.assert_array_equal(s, all_s[ids % (1920 * 40)])
        ref = measure(b, s)
        final, records = mix(ids, z, [p], ref)
        self.assertTrue(final)
        self.assertEqual(len(set(final)), len(final))
        self.assertLessEqual(len(final), 64)
        self.assertEqual(
            [records[k]["count"] for k in ("single", "pair", "regime", "triple")], [6, 45, 60, 20]
        )
        ref["hits"] += 1
        with self.assertRaises(AssertionError):
            mix(ids, z, [p], ref)

    def test_pool_balances_mechanisms_and_periods(self):
        rows = np.zeros(1228800, dtype=FIELDS)
        ids = np.asarray(
            [Policy(s * 4, f * 240, d).code for s in range(4) for f in range(8) for d in range(8)]
        )
        pool = build_pool(rows, ids, 208)
        self.assertEqual(len(pool), 192)
        self.assertEqual(len(np.unique(pool)), 192)
        for f in range(8):
            self.assertEqual(sum(Policy.decode(c).family == f for c in pool), 24)
        with self.assertRaises(ValueError):
            build_pool(rows, ids[:0], 208)

    def test_unequal_universes_with_consistent_calendar(self):
        p = fixture()
        second = replace(
            p,
            first=p.first + 3 * 7 * 86400,
            symbols=p.symbols[:-1],
            x=p.x[:, :-1],
            terms=p.terms[:-1],
            max_quote=p.max_quote[:-1],
        )
        z = joined([p, second])
        b, s, a = rebuild(np.array([0, 5]), z, [p, second])
        self.assertEqual(b.shape, (2, 6))
        self.assertEqual(a.shape, b.shape)
        self.assertTrue(np.all(np.isfinite(s)))

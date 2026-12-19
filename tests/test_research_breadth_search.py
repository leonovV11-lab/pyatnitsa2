"""One global budget, fixed schedules, stable tie handling and development-only selection."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_breadth_data import fixture

from research_breadth_data import HISTORY, reserved
from research_breadth_model import HORIZONS, SCHEDULES, Rolling, returns
from research_breadth_search import (
    GRID,
    History,
    Portfolio,
    Rule,
    choose,
    diagnostic,
    portfolio_pool,
    screen_week,
    week,
)


def decisions(p, w=0, mode="core"):
    return week(p, w, Rolling().before(p.first), mode)


class SearchTest(unittest.TestCase):
    def test_grid_decoding_and_baskets(self):
        self.assertEqual(GRID, 1920)
        self.assertEqual(len({tuple(Rule.decode(i).describe().values()) for i in range(GRID)}), GRID)
        for i in [-1, GRID]:
            with self.assertRaises(ValueError):
                Rule.decode(i)
        for c in range(GRID):
            self.assertEqual(Rule.decode(c).code, c)
        b = Portfolio("tilt", (1, 2))
        self.assertEqual(Portfolio.decode(b.describe()), b)
        self.assertEqual(b.fractions(True, True), (3, 1))
        self.assertEqual(Portfolio("breadth", (1, 2)).fractions(True, False), (0, 1))
        with self.assertRaises(ValueError):
            Portfolio("equal", (0, 0))

    def test_different_universes_obey_holdout(self):
        p = fixture(n=60)
        held = np.array([reserved(k) for k in p.names])
        core = decisions(p)
        separate = decisions(p, mode="reserved")
        all_names = decisions(p, mode="all")
        for h in HORIZONS:
            ids = core.orders[h]
            self.assertFalse(held[ids[ids > 0] - 1].any())
            ids = separate.orders[h]
            self.assertTrue(len(ids[ids > 0]))
            self.assertTrue(held[ids[ids > 0] - 1].all())
            np.testing.assert_array_equal(all_names.valid & held[None], separate.valid)
        with self.assertRaises(ValueError):
            decisions(p, mode="bad")

    def test_settled_history_only(self):
        p = fixture()
        past = Rolling()
        fixed = past.before(p.first)
        first = week(p, 0, fixed, "core")
        x = p.x.copy()
        x[HISTORY:] = x[HISTORY:, ::-1]
        other = week(replace(p, x=x), 0, fixed, "core")
        for h in HORIZONS:
            np.testing.assert_array_equal(first.orders[h][0], other.orders[h][0])
        b, s, entries, key, _ = screen_week(p, 0, first)
        self.assertEqual(b.shape, (GRID,))
        self.assertEqual(key.shape[0], GRID)
        self.assertTrue((b >= 0).all() and (s >= 0).all())
        self.assertGreater(entries.sum(), 0)
        for i in (0, 1, 2, 123, 246, 360, 600, 1080, 1800):
            r = Rule.decode(i)
            h, _, ticks = SCHEDULES[r.schedule]
            data = returns(p, 0, h)
            expected = 1.0
            for tick in ticks:
                picks = r.picks(first, tick)
                expected *= sum(data.base[tick, a - 1] if a else 1 for a in picks) / len(picks)
            self.assertAlmostEqual(expected, b[i])

    def test_perfect_information_envelope(self):
        p = fixture()
        orders = decisions(p)
        b, _, _, _, _ = screen_week(p, 0, orders)
        best = diagnostic(p, 0, orders)
        self.assertGreaterEqual(best[0] + 1e-10, b.max())
        self.assertGreaterEqual(best[0] + 1e-10, best[-1])
        self.assertGreaterEqual(best[-1], 1)

    def test_compact_search_and_validation_guard(self):
        p = fixture(weeks=8)
        history = History(8)
        for i in range(p.weeks):
            history.append(p, i, decisions(p, i))
        rows = history.records(np.array([0, 4, 8]))
        usable = portfolio_pool(rows, 8, limit=12)
        self.assertEqual(len(set(usable)), 12)
        self.assertEqual(len(set(rows["digest"][usable].tolist())), 12)
        with self.assertRaises(ValueError):
            choose(history, np.array([0, 4, 8]))
        with self.assertRaises(ValueError):
            history.append(p, 0, decisions(p))

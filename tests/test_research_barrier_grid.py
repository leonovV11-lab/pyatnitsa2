"""Event timing, missing prices and distinct executed histories on an artificial market."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_barrier_data import fixture

from research_barrier_data import HISTORY, TICK, WEEK
from research_barrier_grid import (
    EXITS,
    GRID,
    SCHEDULES,
    Policy,
    fingerprints,
    joined,
    paths,
    schedules_table,
    slot_table,
)
from research_relay_grid import revenue


def change(p, items):
    x = p.x.copy()
    for (w, bar, coin), values in items.items():
        i = HISTORY + w * WEEK + bar
        if values is None:
            x[i, coin] = np.nan
        else:
            o, h, low, c = values
            x[i, coin] = [o, h, low, c, 4000, 4000 * c]
    return replace(p, x=x)


class GridTest(unittest.TestCase):
    def test_grid_size_calendar_and_identities(self):
        self.assertEqual(GRID, 1228800)
        self.assertEqual(len(set(EXITS)), 40)
        self.assertEqual(len(SCHEDULES), 16)
        for plan in SCHEDULES:
            slots = plan.slots()
            for i, (tick, hold) in enumerate(slots):
                limit = slots[i + 1][0] * TICK if i + 1 < len(slots) else WEEK
                self.assertLessEqual(tick, 24)
                self.assertLess(tick * TICK + 4 + hold + 4, limit)
                self.assertGreaterEqual(hold, 84)
        for c in (-1, GRID):
            with self.assertRaises(ValueError):
                Policy.decode(c)
        for c in (0, 1, 39, 40, 41, 88365, GRID - 1):
            self.assertEqual(Policy.decode(c).describe()["code"], c)
        self.assertEqual(Policy.decode(GRID - 1).family, 7)

    def test_use_close_then_wait_for_sell(self):
        p = change(
            fixture(flat=True),
            {
                (0, 1, 0): (100, 190, 20, 100),
                (0, 2, 0): (100, 120, 72, 97),
                (0, 3, 0): (100, 110, 99, 102),
                (0, 4, 0): (91, 101, 90, 100),
            },
        )
        z = slot_table([p], 0, 84)
        stop = EXITS.index((0.03, 0.04, False))
        self.assertEqual(z.elapsed[stop, 0, 1], 3)
        self.assertAlmostEqual(z.base[stop, 0, 1], revenue(0.91, 0.002, 0.0015))
        self.assertAlmostEqual(z.stress[stop, 0, 1], revenue(100 / 91, 0.004, 0.003))
        self.assertEqual(z.elapsed[0, 0, 1], 84)
        self.assertEqual(z.base[0, 0, 0], 1)

    def test_trailing_threshold_and_no_lookahead(self):
        p = change(
            fixture(flat=True),
            {
                (0, 1, 0): (100, 116, 95, 102),
                (0, 2, 0): (102, 103, 95, 98),
                (0, 3, 0): (98, 111, 97, 110),
                (0, 4, 0): (110, 111, 97, 107),
                (0, 6, 0): (109, 112, 106, 108),
            },
        )
        trailing = EXITS.index((0, 0, True))
        target = EXITS.index((0, 0.07, False))
        z = slot_table([p], 0, 84)
        self.assertEqual(z.elapsed[trailing, 0, 1], 5)
        self.assertEqual(z.elapsed[target, 0, 1], 4)
        later = change(p, {(0, 7, 0): (111, 116, 76, 80)})
        self.assertEqual(z.base[trailing, 0, 1], slot_table([later], 0, 84).base[trailing, 0, 1])

    def test_exit_grace_and_skipped_open(self):
        p = change(
            fixture(flat=True),
            {**{(w, t, 0): None for w in (0, 1) for t in range(85, 89 + w)}, (2, 1, 0): None},
        )
        z = slot_table([p], 0, 84)
        self.assertEqual(z.elapsed[0, :, 1].tolist(), [88, 88, 0])
        self.assertGreater(z.base[0, 0, 1], 0)
        self.assertEqual(z.base[0, 1, 1], 0)
        self.assertEqual(z.base[0, 2, 1], 1)

    def test_after_zero_no_new_orders(self):
        p = change(fixture(flat=True), {(0, t, 0): None for t in range(85, 90)})
        slots = schedules_table([p], 0)
        buy = np.ones((1, 3, 28), dtype="u1")
        filled, b, _ = paths(slots, buy)
        self.assertEqual(filled.shape, (40, 3, 28))
        self.assertEqual(np.count_nonzero(filled[0]), 1)
        self.assertEqual(b[0].tolist(), [0, 1, 1])
        self.assertEqual(len(np.unique(fingerprints(filled))), 1)

    def test_histories_distinguish_execution_not_parameters(self):
        p = change(fixture(flat=True), {(0, 1, 0): (100, 105, 99, 105)})
        slots = schedules_table([p], 0)
        buy = np.ones((2, 3, 28), dtype="u1")
        buy[1, 2, 0] = 2
        filled, b, s = paths(slots, buy)
        self.assertEqual(b.shape, s.shape)
        key = fingerprints(filled)
        self.assertEqual(key[0], key[EXITS.index((0.08, 0, False))])
        self.assertNotEqual(key[0], key[EXITS.index((0.08, 0.04, False))])
        self.assertNotEqual(key[0], key[40])
        self.assertEqual(len(np.unique(fingerprints(paths(slots, buy * 0)[0]))), 1)

    def test_join_requires_contiguous_panels(self):
        p = fixture()
        with self.assertRaises(ValueError):
            joined([p, p])

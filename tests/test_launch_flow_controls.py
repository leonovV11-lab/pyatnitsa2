"""Post-registration execution and information diagnostics."""

import unittest
from decimal import Decimal

import numpy as np
from test_launch_flow_study import exercise, sample

from research_launch_day_source import DAY
from research_launch_flow_controls import bookset, change_step, hindsight, iterate
from research_launch_okx_fills import Grid
from research_launch_okx_source import START


class Sensitivity(unittest.TestCase):
    def test_tick_size_scaling_never_changes_lots(self):
        g = Grid(Decimal(".001"), Decimal(".1"), 10)
        out = change_step((g,), -1)
        self.assertEqual(out[0], Grid(g.lot, Decimal(".01"), 10))
        self.assertEqual(change_step((g,), 1)[0].tick, Decimal("1.0"))
        self.assertRaises(ValueError, change_step, (g,), -3)
        sets = bookset("Q", ("A",), (g,), START, START + DAY)
        self.assertEqual(sets["reference"].costs, sets["fine"].costs)

    def test_unavailable_and_losing_rows_are_excluded_from_the_oracle(self):
        z = hindsight(
            np.asarray([0.05, 0.01, 0.02, -0.01, np.nan, 0.0]),
            np.array([10.0, 300.0, 120.0, 100.0, 3.0, 150.0]),
        )
        np.testing.assert_equal(z["rank"], [3, 2, 1, 0, 0, 0])
        self.assertTrue(np.isnan(z["p_win"]).all())

    def test_zero_cost_replay_and_legacy_do_not_replace_original_results(self):
        s = exercise()
        pnl = s.books["flow"].summary()["final"]
        separate, _ = sample(True)
        books, old, compared = iterate(
            "D", s.start, s.stop, separate, s.train, s.scores
        )
        self.assertEqual(len(old["tick"]), 192)
        self.assertEqual(compared, 0)
        self.assertEqual(books["reference"].summary()["final"], pnl)
        self.assertEqual(books["no_cost"].summary()["fee"], 0.0)
        free = books["no_cost"]
        self.assertEqual(free.costs.impact, 0.0)
        self.assertGreater(len(free.fills), 0)
        # Rounding to the grid still costs up to one tick per unit.
        for event in free.fills:
            grid = free.grids[free.names.index(event["symbol"][:-5])]
            self.assertLess(
                abs(event["price"] - event["ref"]), float(grid.tick) + 1e-13
            )
            self.assertAlmostEqual(
                event["impact"],
                abs(event["price"] - event["ref"]) * float(grid.lot) * event["steps"],
                places=10,
            )
        self.assertEqual(len(books["legacy"].curve), 577)
        self.assertEqual(books["hindsight"].summary()["days"], 2)
        self.assertEqual(s.books["flow"].summary()["final"], pnl)

"""Conditional flow and calendar controls for the separate market cohorts."""
import unittest
from decimal import Decimal

import numpy as np

from research_spot_cohorts import GROUPS, cohort_orders
from research_spot_portfolio import (
    CLOSE,
    DAY,
    QUOTE,
    Tape,
    Terms,
    midnight,
)
from research_spot_signals import HISTORY
from research_spot_sources import FLOW, FOUR_HOURS, positioning


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.first = midnight("2024-12-30")
        self.n = HISTORY+12
        self.start = self.first-HISTORY*DAY
        limits = Terms(*map(Decimal, (".01", ".01", ".01", "1000", "5")))
        data = np.full((8, self.n, len(FLOW)), 100.0)
        data[QUOTE] = 3e6
        data[CLOSE, :, :] += np.arange(self.n)[:, None]
        self.tape = Tape(self.start, FLOW, (limits,)*len(FLOW), data)
        self.spot = np.ones((self.n, len(FLOW)), dtype=float)
        self.crowd = np.zeros((self.n, 9, 3))
        self.crowd[:, :, 2] = 1

    def test_cohort_membership_preserves_rank_across_subsets(self):
        self.assertEqual(tuple(k for g in list(GROUPS.values())[:3] for k in g), FLOW[3:])
        self.assertEqual(GROUPS["all"], FLOW[3:])
        self.crowd[HISTORY, :, 0] = np.arange(1, 10)
        self.spot[HISTORY, 8] = -1
        orders = cohort_orders(self.tape, self.spot, self.crowd, GROUPS["second"], self.first)
        self.assertEqual(orders["position"][HISTORY].buy, (8, 7, 6))
        self.assertEqual(orders["position_flow"][HISTORY].buy, (7, 6))
        self.assertEqual(set(orders["trio_price"][HISTORY].buy), {6, 7, 8})
        self.assertFalse(orders["position"][HISTORY+1].buy)
        self.assertEqual(len(orders["position"]), 12)

    def test_future_prices_flows_and_metric_changes_cannot_change_current_decision(self):
        self.crowd[HISTORY, 1, 0] = 1
        before = cohort_orders(self.tape, self.spot, self.crowd, GROUPS["all"], self.first)
        self.assertEqual(before["position_flow"][HISTORY].buy, (4,))
        self.tape.bars[:, HISTORY:, :] *= .01
        self.crowd[HISTORY+1:] = 1
        self.spot[HISTORY+1:] = np.nan
        after = cohort_orders(self.tape, self.spot, self.crowd, GROUPS["all"], self.first)
        for k, series in after.items():
            self.assertEqual(before[k][HISTORY], series[HISTORY])
        with self.assertRaises(ValueError):
            cohort_orders(self.tape, self.spot, self.crowd, ("BTCUSDT",), self.first)
        with self.assertRaises(ValueError):
            cohort_orders(self.tape, self.spot, self.crowd, GROUPS["all"], self.first-DAY)

    def test_older_metrics_only_no_backfill_and_invalid_grid_refused(self):
        grid = self.first - 3600 + np.arange(-42, 7)*FOUR_HOURS
        raw = np.ones((len(grid), 7))
        raw[:, 0] = grid
        raw[-7, 1] = 2
        raw[-7, 5] = 3
        series = positioning(grid, raw, np.array([self.first]))
        np.testing.assert_allclose(series, [[np.log(2), 0, np.log(3)]])
        raw[-7] = np.nan
        self.assertTrue(np.isnan(positioning(grid, raw, np.array([self.first]))).all())
        raw[-7] = 1
        raw[-7, 0] = grid[-7]+300
        with self.assertRaises(ValueError):
            positioning(grid, raw, np.array([self.first]))
        with self.assertRaises(ValueError):
            positioning(grid[:-1], raw, np.array([self.first]))

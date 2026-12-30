"""The ceiling concerns account growth. Neither leg profits nor a simulated strategy."""

import unittest

import numpy as np

from research_launch_barrier_capacity import (
    assemble,
    audit,
    buckets,
    price_rows,
    record,
)
from research_launch_barrier_ceiling import SCALE, Arc
from research_launch_day_source import DAY, origin


class Constraints(unittest.TestCase):
    def test_growth_requirements_and_flat_budget_are_separate(self):
        start = origin("2026-11-22")
        d = [Arc(0, 0, 1, 1, False, 51 * SCALE), Arc(1, 0, 2, 1, True, 51 * SCALE)]
        prices = [{}, {}]
        rows, report = audit(start, start + 2 * DAY, d, prices)
        self.assertEqual((report["below_50"], report["exclusions"]), (0, 1))
        self.assertEqual(rows[0]["target_gain"], 50.0)
        self.assertEqual(rows[1]["target_gain"], 52.5)
        self.assertEqual(rows[1]["upper_cash"], 51.0)
        self.assertEqual(report["required_final"], 1102.5)
        self.assertEqual(report["upper_final"], 1102.0)
        self.assertEqual(report["first_failure"], "2026-11-23")

    def test_empty_days_and_closing_inventory_remain_in_the_calendar(self):
        start = origin("2026-12-19")
        arcs = [Arc(1, 0, 2, 1, False, 220 * SCALE)]
        rows, report = audit(start, start + 3 * DAY, arcs, [{}] * 3)
        self.assertEqual(len(rows), 3)
        self.assertEqual((report["below_50"], report["exclusions"]), (2, 2))
        self.assertEqual(report["first_failure"], "2026-12-19")
        self.assertGreater(report["upper_final"], report["required_final"])
        self.assertRaises(ValueError, audit, start, start + 2 * DAY, arcs, [{}])
        self.assertRaises(ValueError, buckets, arcs, 1)

    def test_all_integer_certificates_can_be_reconstructed(self):
        arcs = [Arc(0, 0, 2, 0, True, 15), Arc(0, 1, 5, 1, False, 22)]
        prices = [{("held", 0, -1): 5, ("asset", 0, 0): 20, ("entry", 1, -1): 7}, {}]
        z = record(arcs, [0, 1], prices)
        a, p, ids = assemble(z, 2)
        self.assertEqual((arcs, prices, [0, 1]), (a, p, ids))
        self.assertEqual(price_rows(prices).dtype, np.int64)
        self.assertRaises(
            ValueError,
            assemble,
            {**z, "prices": np.vstack((z["prices"], z["prices"][0]))},
            2,
        )
        self.assertRaises(
            ValueError, assemble, {**z, "prices": z["prices"].astype(float)}, 2
        )
        self.assertRaises(ValueError, assemble, {**z, "arcs": z["arcs"][:, :-1]}, 2)

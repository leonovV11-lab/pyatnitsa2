"""Optimistic bounds must include either type, even on an unobserved tape."""

import unittest
from decimal import Decimal as D

import numpy as np

from research_launch_barrier_ceiling import SCALE, ceilings
from research_launch_day_source import DAY, origin
from research_launch_okx_fills import Grid
from research_launch_resting_capacity import aggregate, paired


def panel():
    return np.tile([100.0, 100.0, 100.0, 100.0, 10000.0, 1000000.0, 1.0], (DAY * 2, 1))


class MixedBounds(unittest.TestCase):
    g = Grid(D(".01"), D(".01"), 5)

    def test_large_q_limit_and_both_flavors_no_cash_cap(self):
        a = panel()
        a[2:, :4] = 110.0
        a[2:, 5] = 110.0 * a[2:, 4]
        x = paired(a, self.g, 0, 100.0, 1000.0, 2)
        self.assertEqual(len(x), 1)
        self.assertGreater(x[0]["market"] / SCALE, 79.0)
        self.assertGreater(x[0]["passive"], x[0]["market"])
        self.assertEqual(x[0]["mixed"], x[0]["passive"])
        fixed = paired(a, self.g, 0, 100.0, 100.0, 2)
        self.assertEqual(
            fixed[0]["market"], ceilings(a, self.g, 0, 100.0, 100.0, 2)[0].gain
        )

    def test_passive_partial_with_tail_and_no_market(self):
        a = panel()
        a[1, 4:6] = [1.1, 110.0]
        a[2:, :4] = 120.0
        a[2:, 5] = 120.0 * a[2:, 4]
        r = paired(a, self.g, 0, 100.0, 500.0, 0)
        self.assertEqual(r, [])
        a[1, 4:6] = [2.1, 210.0]
        r = paired(a, self.g, 0, 100.0, 500.0, 0)
        self.assertEqual(r[0]["market"], 0)
        self.assertGreater(r[0]["passive"], 0)
        a[0, 3] = 110.0
        self.assertEqual(paired(a, self.g, 0, 100.0, 500.0, 0), [])
        self.assertEqual(paired(a, self.g, 2 * DAY - 12, 100.0, 500.0, 0), [])

    def test_carry_and_zero_days(self):
        a = panel()
        a[DAY:, :4] = 111.0
        a[DAY:, 5] = 111.0 * a[DAY:, 4]
        rows = paired(a, self.g, DAY - 6, 100.0, 500.0, 0)
        self.assertEqual([r["day"] for r in rows], [0, 1])
        t = origin("2026-08-01")
        days, accounts = aggregate(t, t + 3 * DAY, rows)
        self.assertEqual(len(days), 3)
        self.assertEqual(days[2]["market"], 0)
        self.assertEqual(accounts["mixed"]["days"], 3)
        self.assertGreaterEqual(accounts["mixed"]["below_50"], 1)
        self.assertRaises(ValueError, aggregate, t, t + DAY, rows)
        self.assertRaises(ValueError, aggregate, t, t + 2 * DAY, rows + rows)
        rows[0]["market"] = rows[0]["mixed"] + 1
        self.assertRaises(ValueError, aggregate, t, t + 2 * DAY, rows)

    def test_constant_capital_and_compound_thresholds_are_separate(self):
        t = origin("2026-08-01")
        rows = [
            {
                "tick": j * DAY,
                "asset": 0,
                "day": j,
                "market": 50 * SCALE,
                "passive": 0,
                "mixed": 50 * SCALE,
            }
            for j in range(4)
        ]
        d, a = aggregate(t, t + 4 * DAY, rows)
        self.assertEqual(a["mixed"]["below_50"], 0)
        self.assertEqual(a["mixed"]["exclusions"], 3)
        self.assertEqual(a["market"]["prefix_exclusions"], 3)
        self.assertEqual(a["passive"]["exclusions"], 4)
        self.assertEqual(d[0]["target_gain"], 50.0)
        self.assertEqual(d[1]["target_gain"], 52.5)

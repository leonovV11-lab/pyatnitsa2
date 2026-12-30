"""Cash from a written-off remainder can never fund an earlier decision."""

import unittest
from decimal import Decimal as D

import numpy as np

from research_launch_okx_fills import Grid
from research_launch_okx_residual import recover

G = Grid(D(1), D("0.001"), 10)


def raw(n=8):
    return np.tile([1.0, 1.0, 1.0, 1.0, 1000.0, 1000.0, 1.0], (n, 1, 1))


def written(end, steps):
    return {
        "symbol": "AAA-USDT",
        "end": end,
        "status": "writeoff",
        "steps": steps,
        "ref": 1.0,
        "cash": 0.0,
        "writeoff": float(steps),
    }


class Recover(unittest.TestCase):
    def test_cannot_sell_earlier_collect_less_than_nominal(self):
        z = raw()
        sales, left, s = recover(("AAA",), (G,), z, 100, 108, [written(104, 12)], [])
        self.assertEqual([q["end"] for q in sales], [105])
        self.assertEqual(left[0]["steps"], 2)
        self.assertFalse(left[0]["sellable"])
        self.assertAlmostEqual(s["cash"], 10 * 0.998 * 0.998)
        self.assertAlmostEqual(s["removed"], 12)
        self.assertAlmostEqual(s["marked"], 2.0)

    def test_aggregate_dust_once_and_obey_conflict_and_venue(self):
        z = raw()
        z[4] = np.nan
        s1 = written(101, 7)
        s2 = written(103, 8)
        sales, left, s = recover(("AAA",), (G,), z, 100, 108, [s1, s2], [(104, "AAA")])
        self.assertEqual([(q["end"], q["steps"]) for q in sales], [(106, 10)])
        self.assertEqual(left[0]["steps"], 5)
        self.assertEqual(s["removed"], 15.0)
        self.assertTrue(s["cash"] < s["removed"])

    def test_no_future_values_for_final_writeoff(self):
        z = raw()
        sales, left, s = recover(("AAA",), (G,), z, 100, 105, [written(105, 20)], [])
        self.assertFalse(sales)
        self.assertEqual(left[0]["steps"], 20)
        self.assertTrue(left[0]["sellable"])
        self.assertEqual(s["cash"], 0.0)
        self.assertRaises(
            ValueError, recover, ("AAA",), (G,), z, 100, 105, [written(106, 20)], []
        )
        self.assertRaises(
            ValueError, recover, ("AAA",), (G,), z, 100, 105, [written(101, -1)], []
        )

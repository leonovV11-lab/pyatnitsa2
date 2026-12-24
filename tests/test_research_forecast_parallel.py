import unittest

import numpy as np
from test_research_forecast_model import make_panel

from research_forecast_data import FIRST, VENUES, WEEK, Panel
from research_forecast_model import fit
from research_forecast_parallel import concurrency, forecasts, select


class Batch(unittest.TestCase):
    def setUp(self):
        self.panels = {v: make_panel(venue=v) for v in VENUES}
        self.model = fit(self.panels["binance"], FIRST)

    def test_equivalence_and_no_future_data(self):
        one = list(forecasts(self.panels, self.model, FIRST, 2, 1))
        parallel = list(forecasts(self.panels, self.model, FIRST, 2, 2))
        self.assertEqual([r for r, _ in one], [r for r, _ in parallel])
        self.assertEqual(len(one[0][0]), 20)
        self.assertEqual({r["venue"] for r in one[0][0]}, set(VENUES))
        self.assertTrue(all(r["stamp"] == FIRST + WEEK for r in one[1][0]))
        slow = self.panels["okx"]
        z = slow.x.copy()
        z[-28:] = np.nan
        self.panels["okx"] = Panel("okx", slow.first, slow.names, z)
        new = list(forecasts(self.panels, self.model, FIRST, 2, 1))
        self.assertEqual(one[0][0], new[0][0])
        self.assertNotEqual(one[1][0], new[1][0])
        for k in (0, 9):
            with self.assertRaises(ValueError):
                list(forecasts(self.panels, self.model, FIRST, 1, k))
        with self.assertRaises(ValueError):
            list(forecasts(self.panels, self.model, FIRST - WEEK, 1, 1))

    def test_unique_across_venues_no_repeat_capital(self):
        rows = [
            {"venue": v, "symbol": s, "eligible": True, "rank": 5 - j}
            for v in VENUES
            for j, s in enumerate("ABCDEFGH")
        ]
        slot = select(rows, VENUES, 2)
        self.assertEqual(len(slot), 8)
        self.assertEqual(len({s for v, s in slot}), 8)
        self.assertEqual(slot, select(rows[::-1], VENUES, 2))
        self.assertEqual(len(select(rows, ("binance",), 4)), 4)
        with self.assertRaises(ValueError):
            select(rows + [rows[0]], VENUES, 2)

    def test_overlap_is_measured(self):
        def row(i, l, h):
            return {
                "pid": i,
                "begin_ns": l,
                "finish_ns": h,
                "stamp": FIRST,
                "rows": 30,
                "observed": 20,
                "cpu_ns": 1,
            }

        r = concurrency([row(1, 10, 30), row(2, 20, 40), row(3, 30, 50)])
        self.assertEqual(r["peak_processes"], 2)
        self.assertEqual(r["parallel_weeks"], 1)
        self.assertEqual(r["overlap_ns"], 20)
        self.assertEqual(
            concurrency([row(1, 10, 30), row(2, 30, 50)])["parallel_weeks"], 0
        )

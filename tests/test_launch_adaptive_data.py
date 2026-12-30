import unittest

import numpy as np

from research_launch_adaptive_data import all_cached, append_rows, calendar, members
from research_launch_day_source import DAY, origin
from research_launch_okx_capture import parameters
from research_launch_okx_source import RANGES, START, STOP, active, first_tick


class Periods(unittest.TestCase):
    def test_fixed_market_and_historical_periods(self):
        self.assertEqual(
            [len(members(k)) for k in ("Q9", "Q10", "Q11", "Q12", "U")],
            [93, 93, 98, 103, 286],
        )
        self.assertEqual(first_tick(active()["BTC"], "Q9"), origin("2021-09-01"))
        self.assertEqual(RANGES["U"], (STOP, STOP + DAY))
        for a, b in zip(("Q9", "Q10", "Q11"), ("Q10", "Q11", "Q12"), strict=True):
            self.assertEqual(RANGES[a][1], RANGES[b][0])
        self.assertEqual(RANGES["Q12"][1], origin("2022-01-01"))
        self.assertRaises(
            ValueError, parameters, active()["STRN"], origin("2022-01-01"), "Q12"
        )
        self.assertRaises(ValueError, parameters, active()["BTC"], STOP + DAY + 1, "U")
        self.assertRaises(ValueError, members, "O")

    def test_only_closed_dates_and_right_size(self):
        q = calendar("Q")
        self.assertEqual(q[2] - q[1], 92 * DAY)
        self.assertEqual(q[1] - q[0], 697 * 12)
        self.assertEqual(calendar("U")[1:], (STOP, STOP + DAY))
        self.assertEqual(calendar("O")[1:], (START, STOP))
        self.assertEqual(calendar("B")[2], START)
        self.assertRaises(ValueError, calendar, "P")

    def test_clipping_prevents_double_counting(self):
        z = np.full((5, 1, 7), np.nan)
        qs = np.zeros((5, 9))
        qs[:, 3] = np.arange(1, 6)
        times = np.arange(5)
        self.assertEqual(append_rows(z, 0, -3, times, qs), 2)
        self.assertEqual(append_rows(z, 0, 2, times, qs), 3)
        self.assertEqual(z[:, 0, 3].tolist(), [4, 5, 1, 2, 3])
        self.assertRaises(ValueError, append_rows, z, 0, 2, times, qs)
        self.assertRaises(ValueError, append_rows, z, 0, 11, times[::-1], qs)

    def test_group_cross_checks_manifest_and_files(self):
        self.assertTrue(all_cached({"Q9": 1, "Q10": 1, "Q11": 1, "Q12": 1}, "Q"))
        self.assertFalse(all_cached({"Q9": 1, "Q10": 1, "Q11": 1}, "Q"))
        self.assertTrue(all_cached({"U": 1}, "U"))
        self.assertRaises(ValueError, all_cached, {}, "Z")

"""Daily close sensitivities and the false-positive denominator of visible winners."""

import unittest

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_diagnostic_mark import ledger, signal_days

T = origin("2026-03-19")


class Diagnostics(unittest.TestCase):
    def test_residual_mark_is_not_nominal_cash(self):
        state = {("A-USDT", "early"): (1.5, 10)}
        x = np.tile([10.0, 10.0, 10.0, 10.0, 100.0, 1000.0], (DAY, 1, 1))
        x[-1, 0] = [100.0, 100.0, 100.0, 100.0, 0.0, 0.0]
        row = ledger(T, ("A-USDT",), x, state, {"early": 40.0})[0]
        self.assertAlmostEqual(row["net"], 40.0)
        self.assertEqual(row["age"], 1)
        self.assertEqual(row["writeoffs"], 1)
        self.assertAlmostEqual(row["estimate"], 40.0 + 15.0 * 0.998 * 0.9985)
        self.assertEqual(row["hit"], 1)
        x[8:] = np.nan
        self.assertRaises(ValueError, ledger, T, ("A-USDT",), x, state, {"early": 40.0})

    def test_missed_hits_and_near_peak_entries_stay_in_denominator(self):
        x = np.tile([10.0, 10.0, 10.0, 10.0, 100.0, 1000.0], (DAY, 4, 1))
        x[30:, 0:3] = [14.0, 15.0, 14.0, 14.1, 100.0, 1410.0]
        x[150, 2] = np.nan
        t = T + 36
        records = signal_days(
            t, ("A", "B", "C", "D"), x, {0: t + 24, 1: t + 31, 2: t + 10, 3: t + 11}
        )
        self.assertEqual([a["symbol"] for a in records], ["A", "B", "D"])
        self.assertEqual([a["before"] for a in records], [1, 0, 0])
        self.assertEqual([a["already"] for a in records], [0, 1, 0])
        self.assertEqual(records[0]["minutes"], 35)
        self.assertAlmostEqual(records[0]["change"], 0.0)
        self.assertEqual(records[-1]["minutes"], -1)

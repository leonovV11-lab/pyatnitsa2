from __future__ import annotations

import unittest

import numpy as np

from research_launch_cash_study import arm_for, fields, mature, quality, tickets
from research_launch_panel import WEEK


class CashStudy(unittest.TestCase):
    def test_ticket_order_and_confirmed_cash(self):
        sel = np.array([1, 1, 0, 1, 1], bool)
        rows = {
            "tick": np.array([0, 0, 0, 0, 48]),
            "asset": np.array([0, 1, 2, 3, 4]),
            "eligible": sel,
            "names": np.array(list("ABCDE")),
            "features": np.zeros((5, 35)),
            "turnover": np.array([20000.0, 100000.0, 20000.0, 100000.0, 80000.0]),
        }
        for k in fields():
            rows.setdefault(k, np.ones(5))
        net = np.array([0.02, 0.01, 0.01, -0.01])
        schedule, _ = tickets(rows, net, "full", 2)
        self.assertEqual(schedule, {0: [1, 3, 0]})
        a, _ = tickets(rows, net, "percent", 2)
        self.assertEqual(a, {0: [0, 1, 3]})
        a, _ = tickets(rows, net, "ungated", 2)
        self.assertEqual(a, {0: [1, 3, 0], 48: [4]})
        rows["out_price"] *= 10000.0
        self.assertEqual(tickets(rows, net, "full", 2)[0], schedule)
        self.assertEqual(arm_for("stress"), "full")

    def test_end_is_not_padded(self):
        ticks = np.array([0, 1440, 1632, 1680], dtype=np.int16)
        np.testing.assert_array_equal(mature(ticks, 103, 104, 6), [1, 0, 0, 0])
        np.testing.assert_array_equal(mature(ticks, 0, 52, 7), [1, 1, 1, 1])
        with self.assertRaises(ValueError):
            mature(np.array([WEEK]), 0, 1, 7)

    def test_calibration_compares_wins_given_fills_separately(self):
        obs = {
            "net": np.array([0.0, -0.04, 0.03]),
            "entry": np.array([-1, 1, 1]),
            "why": np.array([1, 2, 4]),
            "early": np.array([False, False, True]),
            "lead": np.array([-1, 75, 90]),
        }
        f = {
            "net": np.array([0.02, 0.01, 0.04]),
            "positive": np.full(3, 0.4),
            "positive_if_filled": np.array([0.5, 0.6, 0.8]),
            "stop": np.full(3, 0.25),
            "early": np.full(3, 0.15),
            "filled": np.full(3, 0.7),
        }
        a = quality(obs, f, np.ones(3, bool))
        self.assertAlmostEqual(a["positive_rate"], 1 / 3)
        self.assertAlmostEqual(a["win_if_filled"], 0.5)
        self.assertAlmostEqual(a["forecast_win_if_filled"], 0.7)
        self.assertAlmostEqual(a["stop_rate"], 1 / 3)
        self.assertEqual(a["median_lead"], 90)
        self.assertIsNone(quality(obs, f, np.zeros(3, bool))["mean_net"])

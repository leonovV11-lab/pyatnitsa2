import unittest

import numpy as np

from research_launch_capture_study import evidence, frozen_purchase, header, settle
from research_launch_paths import BUY, SELL, STOP, TAKE


def scenario():
    return {
        "entry_price": np.array([100.0]),
        "why": np.array([STOP]),
        "due": np.array([20]),
        "sale_cap": np.array([[0.1, 0.2, 0.3, 0.0, 0.1, 0.1]]),
        "sale_price": np.array([[99.0, 97.0, 95.0, 0.0, 100.0, 98.0]]),
    }


class CaptureStudy(unittest.TestCase):
    def test_exit_evidence_rejects_delayed_trigger_or_intrabar_claim(self):
        x = {"tick": np.array([0]), "asset": np.array([1])}
        tape = {
            "ids": np.array([1]),
            "marks": np.array([[100.0], [100.0], [104.5], [106.0]]),
        }
        d = {
            "due": np.array([4]),
            "entry_price": np.array([100.0]),
            "why": np.array([TAKE]),
        }
        self.assertEqual(evidence(x, tape, d), [(104.5, 100.0, 100.0)])
        d["due"][0] = 5
        with self.assertRaises(ValueError):
            evidence(x, tape, d)
        d["due"][0] = 3
        with self.assertRaises(ValueError):
            evidence(x, tape, d)

    def test_writeoff_caps_and_no_selling_whole_order_twice(self):
        d = scenario()
        proceeds, parts, tail = settle(d, 0, 1)
        self.assertAlmostEqual(proceeds, (9.9 + 19.4 + 28.5 + 10 + 9.8) * SELL)
        self.assertEqual(parts, 5)
        self.assertAlmostEqual(tail, 0.2)
        proceeds, parts, tail = settle(d, 0, 0.25)
        self.assertAlmostEqual(proceeds, (9.9 + 14.55) * SELL)
        self.assertEqual(parts, 2)
        self.assertEqual(tail, 0)

    def test_fixed_purchases_do_not_give_cash_to_unfilled_sales(self):
        a = scenario()
        b = scenario()
        b["why"][0] = TAKE
        b["due"][0] = 8
        b["sale_cap"][0] = 0
        t = {
            "asset": "ABC",
            "signal": "2025-12-29T00:00+03:00",
            "units": 0.25,
            "buy": 100.0,
            "cost": 25 * BUY,
            "why": "stop",
            "pnl": (9.9 + 14.55) * SELL - 25 * BUY,
        }
        result = frozen_purchase(t, 0, a, b, True)
        self.assertTrue(result["earlier"])
        self.assertAlmostEqual(result["revised_pnl"], -25 * BUY)
        t["pnl"] = 0
        with self.assertRaises(ValueError):
            frozen_purchase(t, 0, a, b, True)

    def test_schemas_keep_controls_distinct(self):
        c = header()
        self.assertEqual(len(c), len(set(c)))
        for name in ("", "frequent_", "earlier_", "dense_"):
            for key in ("signal", "bought", "reserved", "pnl"):
                self.assertIn(name + key, c)

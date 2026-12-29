"""Retrospective opportunity ceilings and labels cannot become signals."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_launch_okx_book import config, view
from test_launch_okx_fills import bars

from research_launch_day_trade import BASE
from research_launch_okx_fills import HORIZON
from research_launch_okx_paths import calendar, load_history, mature, strength, upper
from research_launch_okx_source import START


def path(n=20):
    return np.repeat(bars()[:, None, :], n, axis=1)


class Audits(unittest.TestCase):
    def test_mature_and_unknown(self):
        z = path()
        z[1, 1] = np.nan
        z[-1, 2] = np.nan
        x = mature(view(0), z, config()[1], START + HORIZON)
        self.assertTrue(x.filled[0])
        self.assertFalse(x.filled[1])
        self.assertLess(x.net[0], 0.0)
        self.assertEqual(x.net[1], 0.0)
        self.assertTrue(np.isnan(x.change[2]))
        self.assertRaises(
            ValueError, mature, view(0), z, config()[1], START + HORIZON - 1
        )

    def test_hindsight_applies_capacity_to_same_period_and_counts_cash(self):
        z = path()
        z[-1, :] = bars(11)[-1]
        z[-1, -1] = bars(20)[-1]
        x = upper(replace(view(0), ids=np.arange(19)), z)
        self.assertAlmostEqual(x["free"], 0.09)
        self.assertAlmostEqual(x["market_free"], 0.18)
        self.assertLess(x["net"], 0.09)
        self.assertLess(x["net"], x["market"])
        self.assertAlmostEqual(
            x["net"],
            0.9
            * (1.1 * (1 - BASE.fee) ** 2 * (1 - BASE.impact) / (1 + BASE.impact) - 1),
        )
        self.assertRaises(ValueError, calendar, [x, x, x, x])
        day = calendar([{**x, "tick": START + k * 72} for k in range(4)])
        self.assertAlmostEqual(day[0]["free"], 1.09**4 - 1)

    def test_strength_order_uses_instrument_permutation(self):
        n, names = 4, ("AR", "ARB", "BTC", "X")
        history = np.broadcast_to(bars(10)[0], (697, 12, n, 7)).copy()
        history[:, :, 3, 3] = np.linspace(1.0, 3.0, 697)[:, None]
        history[:, :, 2, 3] = np.linspace(1.0, 2.0, 697)[:, None]
        z = replace(view(0, n), names=names)
        self.assertEqual(strength(z, history).tolist(), [3, 2])

    def test_offline_input_requires_receipt_and_full_inventory(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            self.assertRaises(FileNotFoundError, load_history, p, p / "x")
            (p / "x").write_text("{}")
            self.assertRaises(ValueError, load_history, p, p / "x")

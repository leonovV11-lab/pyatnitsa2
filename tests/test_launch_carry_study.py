"""Whole calendar, signal, mark and budget checks on controlled market paths."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_carry_book import POLICIES
from research_launch_carry_market import Span
from research_launch_carry_rank import WINDOW
from research_launch_carry_study import account, export, replay
from research_launch_day_source import origin

T = origin("2026-12-01")
NAMES = ("AAAUSDT", "BNBUSDT", "BTCUSDT", "KGSTUSDT", "SOLUSDT")
INTERVAL = Span(T, T + 2 * 288)


def data(r=0.0, begin=-WINDOW, stop=48, zero=False):
    for h in range(begin, stop):
        b = np.ones((12, len(NAMES), 9))
        close = 100.0 + min(h + 1, 0) * 0.02 if h < 0 else 100.0 * (1 + r) ** h
        b[:, :, :4] = close
        b[:, :, 4] = 1000.0
        b[:, :, 5] = 1000.0 * close
        if zero:
            b[:] = np.nan
        yield T + h * 12, b


class Replay(unittest.TestCase):
    def test_same_reservations_different_future_and_trade_frequency(self):
        a, rows, stats = replay(INTERVAL, NAMES, data())
        b, other, _ = replay(INTERVAL, NAMES, data(0.02))
        self.assertEqual(tuple(a), POLICIES)
        self.assertEqual(len(stats), 48)
        self.assertEqual(len(rows["tick"]), 48 * len(NAMES))
        for k in a:
            self.assertLess(a[k].cash, 1000.0)
            self.assertFalse(a[k].held)
            self.assertEqual(len(a[k].curve), 577)
            self.assertEqual(a[k].orders[0]["reserve"], b[k].orders[0]["reserve"])
        self.assertNotIn("KGSTUSDT", {x["symbol"] for x in a["screened"].orders})
        self.assertEqual(a["carry"].opens, len(NAMES))
        self.assertEqual(a["forced"].opens, len(NAMES) * 16)
        self.assertLess(a["forced"].cash, a["carry"].cash)
        self.assertEqual(account(a["carry"])["hit"], 0)
        self.assertEqual(account(b["carry"])["hit"], 2)
        self.assertEqual(account(b["carry"])["up"], 2)
        self.assertTrue(np.allclose(rows["ret24"][:125], 0.0))
        self.assertTrue(np.isnan(rows["ret24"][125:]).all())
        self.assertGreater(other["ret24"][0], 0.5)
        self.assertTrue(np.array_equal(rows["score"][:5], other["score"][:5]))

    def test_missing_eligibility_and_period_integrity(self):
        a, r, h = replay(INTERVAL, NAMES, data(zero=True))
        self.assertEqual(len(h), 48)
        self.assertEqual(len(r["asset"]), 0)
        for ledger in a.values():
            s = account(ledger)
            self.assertEqual((s["flat"], s["empty"], s["hit"]), (2, 2, 0))
            self.assertEqual(s["final"], 1000.0)
        for path in (data(begin=-WINDOW + 1), data(stop=47), data(stop=49)):
            with self.assertRaises(ValueError):
                replay(INTERVAL, NAMES, path)

    def test_portable_output_and_no_overwrite(self):
        books, rows, hours = replay(INTERVAL, NAMES, data())
        with TemporaryDirectory() as path:
            root = Path(path) / "s"
            result = export(root, INTERVAL, {}, books, rows, hours)
            self.assertEqual(result["quality"]["forecasts"], 240)
            self.assertEqual(result["quality"]["labels"], 125)
            self.assertEqual(len(result["accounts"]), len(POLICIES))
            self.assertEqual(len(result["sha256"]), 8)
            self.assertTrue((root / "summary.json").exists())
            self.assertRaises(
                ValueError, export, root, INTERVAL, {}, books, rows, hours
            )

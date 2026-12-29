"""End-to-end replay with no network, compressed inputs and synthetic candles."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from research_launch_day_features import context
from research_launch_day_input import add, read_panel, write_panel
from research_launch_day_model import POLICIES
from research_launch_day_source import DAY, STEP, WARM, Series, origin
from research_launch_day_study import days_table, replay, totals

DATE = "2023-05-01"
SPEC = Series("USDT", DATE, "2023-05-03", "2023-02", 0, 0)


def source(root):
    names = ("BTCUSDT", "ETHUSDT", "XRPUSDT")
    a = np.ones((DAY, len(names), 9))
    a[:, :, 4:6] = 50000
    a[:, :, 7:] = 25000
    p = context(origin(DATE), names, a)
    out = add(p, a[:STEP])
    for k in range(-WARM, 2, 25):
        rows = []
        for t in range(k * DAY, min(2, k + 25) * DAY, STEP):
            m = out["meta"].copy()
            m[0] += t
            rows.append({**out, "meta": m})
        path = root / f"p{k}.npz"
        sha = write_panel(path, rows, names)
        b = read_panel(path, sha)
        for j in range(len(rows)):
            yield b, j


class EndToEnd(unittest.TestCase):
    def test_continuous_cash_and_empty_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            b, panels, rows, models = replay(source(Path(tmp)), SPEC)
            self.assertEqual(len(rows["asset"]), 48)
            self.assertEqual(len(models), 1)
            self.assertEqual(len(panels), 16)
            self.assertEqual(models[0]["last_validation"], origin(DATE) - DAY - STEP)
            self.assertEqual(len(b["active"].orders), 48)
            self.assertEqual(len(b["adjusted"].orders), 0)
            self.assertEqual(len(b["adjusted"].equity), 577)
            daily = days_table(SPEC, b, panels)
            self.assertEqual(len(daily), 8)
            p = totals(daily)
            self.assertEqual(set(p), set(POLICIES))
            self.assertEqual(p["adjusted"]["flat"], 2)
            self.assertEqual(p["adjusted"]["hit"], 0)
            self.assertLess(p["active"]["final"], 1000)
            self.assertLess(p["active"]["worst"], 0)
            r = [z for z in daily if z["policy"] == "active"]
            self.assertAlmostEqual(r[1]["start"], r[0]["end"])
            self.assertEqual(r[1]["date"], "2023-05-02")
            self.assertEqual(r[0]["upper"], 0.0)
            self.assertRaises(ValueError, totals, [])
            self.assertRaises(ValueError, days_table, SPEC, b, panels[:-1])

    def test_cannot_celebrate_partial_history(self):
        self.assertRaises(ValueError, replay, iter(()), SPEC)
        with tempfile.TemporaryDirectory() as tmp:
            it = source(Path(tmp))
            next(it)
            self.assertRaises(ValueError, replay, it, SPEC)

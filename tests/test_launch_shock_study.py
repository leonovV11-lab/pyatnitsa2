"""Cross-check clock, labels and cash settlement across reusable account books."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research_launch_lag_source import locate
from research_launch_shock_study import DATES, SHOCK, simulate, sources_for
from research_launch_universe_cash import LAG


class TestShock(unittest.TestCase):
    def test_calendar_and_seams(self):
        for series, n in (("earlier", 51), ("later", 790), ("case", 1), ("spring", 81)):
            a, b = DATES[series]
            self.assertEqual((b - a) // 288, n)
            self.assertEqual(len(locate(a, b, sources_for(series))), n + 2)
        self.assertEqual(DATES["later"][1], DATES["case"][0])
        self.assertEqual(sources_for("case"), ("next", "video"))
        self.assertRaises(ValueError, sources_for, "unknown")

    def test_shared_profiles_stay_immutable(self):
        self.assertEqual(len(SHOCK), 8)
        self.assertEqual(SHOCK["shock"].lifetime, 24)
        self.assertEqual(LAG["lag"].lifetime, 12)
        self.assertEqual(SHOCK["late"].lag, 2)
        self.assertEqual(SHOCK["zero"].impact, 0.0)
        self.assertEqual(SHOCK["stress"].fee, 0.003)

    def test_no_future_and_correct_horizon(self):
        names = tuple(f"A{j}-USDT" for j in range(10))
        x = np.ones((576, len(names), 6))
        x[:, :, 4:] = 40000
        x[276:288, 0, :4] = 0.94
        x[286, 0, 2] = 0.91
        x[287, 0, 3] = x[287, 0, 1] = 0.941
        x[276:288, 0, 5] = 90000
        x[276:288, 0, 4] = 90000 / 0.94
        x[288:311, 0, :4] = 0.941
        x[288:311, 0, 5] = 40000 * 0.941
        x[311, 0, :4] = 0.985
        x[311, 0, 5] = 40000 * 0.985
        a, b = DATES["case"]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "one"
            s = simulate(out, "case", names, a, b, [(a, x)], {})
            self.assertEqual(s["primary"], "shock")
            self.assertEqual(s["quality"]["decisions"]["shock"], 1)
            self.assertAlmostEqual(s["accounts"]["shock"]["bought"], 1)
            with (out / "deals.csv").open() as g:
                r = next(r for r in csv.DictReader(g) if r["policy"] == "shock")
                self.assertEqual(
                    [int(r[h]) - a for h in ("entry", "trigger", "end")], [2, 24, 26]
                )
                self.assertGreater(float(r["pnl"]), 0.0)
            with (out / "outcomes.csv").open() as g:
                row = next(csv.DictReader(g))
                self.assertEqual(int(row["due"]), a + 24)
                self.assertEqual(float(row["close"]), 0.985)
            self.assertAlmostEqual(
                s["accounts"]["shock"]["net"], s["accounts"]["rolling"]["net"]
            )

import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from live_pressure_watch import PressureWatch
from pressure_policy import HORIZON, assemble

T = 1800000000


def window(now):
    bars = np.array([[100, 101, 99, 100, 1000.0]] * 48)
    bars[36:45, 1:4] = [100.40, 99.70, 100.10]
    bars[-3:, 0:5] = [100.10, 100.60, 100.10, 100.55, 1700]
    frame = pd.DataFrame(
        bars, columns=pd.Index(["open", "high", "low", "close", "volume"])
    )
    frame["ts"] = pd.to_datetime(
        np.arange(now - 48 * 300, now, 300), unit="s", utc=True
    )
    return bars, frame


class ShadowTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.db = Path(t.name) / "study.db"
        self.monitor = PressureWatch(lambda: sqlite3.connect(self.db))

    def call(self, now, t, frame):
        return self.monitor.observe(
            "okx",
            {("BTC/USDT", "5m", 50): (t, frame), ("ETH/USDT", "5m", 50): (t, frame)},
            ["ETH/USDT"],
            now=now,
        )

    def test_shared_rule_frozen_at_first_qualifying_snapshot_and_separate_mark(self):
        bars, frame = window(T)
        pred = assemble(bars, bars, T, "ETH/USDT")
        self.assertTrue(pred.eligible)
        self.assertEqual(self.call(T + 5, T, frame)["ideas"], 1)
        self.assertEqual(self.call(T + 25, T, frame)["new"], 0)
        _, end = window(T + HORIZON)
        end.loc[end.index[-1], "close"] = 100.21
        self.assertEqual(self.call(T + HORIZON - 1, T + HORIZON, end)["settled"], 0)
        self.assertEqual(self.call(T + HORIZON + 7, T + HORIZON, end)["settled"], 1)
        with closing(sqlite3.connect(self.db)) as db:
            t = db.execute(
                "SELECT seen,reference,pressure,return_6h FROM pressure_watch WHERE decision=?",
                (T,),
            ).fetchone()
        self.assertEqual(t[:3], (T + 5, pred.reference, pred.pressure))
        self.assertAlmostEqual(t[3], 100.21 / 100.55 - 1)

    def test_no_backdating_late_or_broken_clocks(self):
        _, frame = window(T)
        self.assertEqual(self.call(T + 300, T, frame)["new"], 0)
        self.assertEqual(self.call(T + 60, T, frame)["new"], 0)
        self.assertEqual(self.call(T - 1, T, frame)["new"], 0)
        frame.loc[frame.index[5], "ts"] = frame.iloc[4].ts
        self.assertEqual(self.call(T + 1, T, frame)["new"], 0)

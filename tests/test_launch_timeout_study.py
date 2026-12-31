"""The diagnostic must replay V30 decisions before it can compare exits."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_reclaim_study import simulate as previous
from research_launch_timeout_study import blocks, run, simulate

T = origin("2024-12-01")
N = ("A-USDT", "B-USDT")


def tape():
    x = np.tile([100.0, 101.0, 99.0, 100.0, 1000.0, 100000.0], (2 * DAY, len(N), 1))
    x[DAY - 3 : DAY, 0] = [100.0, 103.0, 99.0, 102.0, 5000.0, 500000.0]
    x[DAY : DAY + 3, 0] = [102.0, 102.0, 102.0, 102.0, 1000.0, 102000.0]
    x[DAY + 3 : DAY + 7, 0] = [97.0, 97.0, 97.0, 97.0, 1000.0, 97000.0]
    x[DAY + 7 : DAY + 12, 0] = [102.0, 102.0, 102.0, 102.0, 1000.0, 102000.0]
    x[DAY + 12 :, 0] = [110.0, 110.0, 110.0, 110.0, 1000.0, 110000.0]
    return x


def passes(p, x):
    return simulate(p, "past", N, T, T + DAY, [(T, DAY, x)], "a" * 64, None)


class Audit(unittest.TestCase):
    def test_matched_decisions_ledger_and_time_control(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            before = previous(
                p / "old", "year", N, T, T + DAY, [(T, DAY, tape())], "a" * 64, None
            )
            q = passes(p / "new", tape())
            for k in ("immediate", "reclaim"):
                self.assertEqual(q["accounts"][k], before["accounts"][k])
            for f in ("cuts.csv", "watches.csv", "decisions.csv"):
                self.assertEqual(q["sha256"][f], before["sha256"][f])
            self.assertEqual(q["primary"], "time")
            self.assertLess(q["accounts"]["protect"]["net"], 0)
            self.assertGreater(q["accounts"]["time"]["net"], 0)
            self.assertEqual(q["quality"]["paired"]["protect"]["better"], 1)
            self.assertEqual(q["quality"]["paired"]["protect"]["without_best"], 0.0)
            self.assertEqual(q["accounts"]["time"]["bought"], 1)
            self.assertRaises(ValueError, passes, p / "new", tape())

    def test_unchanged_entry_when_later_price_crashes(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = passes(p / "base", tape())
            x = tape()
            x[DAY + 71 :, 0] = [30.0, 30.0, 30.0, 30.0, 1000.0, 30000.0]
            b = passes(p / "bad", x)
            self.assertEqual(
                a["accounts"]["protect"]["net"], b["accounts"]["protect"]["net"]
            )
            self.assertLess(
                b["accounts"]["time"]["net"], b["accounts"]["protect"]["net"]
            )
            self.assertEqual(b["quality"]["paired"]["immediate"]["worse"], 1)

    def test_censorship_writes_both_arms_but_no_invented_gain(self):
        with TemporaryDirectory() as tmp:
            x = tape()
            x[:] = [100.0, 101.0, 99.0, 100.0, 1000.0, 100000.0]
            x[-4:-1, 1] = [100.0, 103.0, 99.0, 102.0, 5000.0, 500000.0]
            p = Path(tmp) / "late"
            z = passes(p, x)
            with (p / "isolated.csv").open() as f:
                items = list(csv.DictReader(f))
            self.assertEqual([r["status"] for r in items], ["censored", "censored"])
            self.assertEqual(z["quality"]["paired"]["protect"]["known"], 0)
            self.assertEqual(z["accounts"]["time"]["bought"], 0)

    def test_calendar_rejects_legacy_sources_and_bad_chunks(self):
        p = Path("unused")
        with patch("research_launch_timeout_study.read_seal", return_value={}):
            self.assertRaises(ValueError, run, "past", p, "a" * 64, p, None, None)
        x = np.arange(4 * DAY, dtype=float)[:, None, None] * np.ones((1, 2, 6))
        packets = list(
            blocks(
                T,
                T + 3 * DAY,
                ((T - DAY + i, x[i : i + 72]) for i in range(0, len(x), 72)),
            )
        )
        self.assertEqual(len(packets), 3)
        for i, (t, n, z) in enumerate(packets):
            self.assertEqual((t, n), (T + i * DAY, DAY))
            np.testing.assert_array_equal(z[: 2 * DAY], x[i * DAY : i * DAY + 2 * DAY])
            self.assertGreaterEqual(len(z), DAY * 2 + (83 if i != 2 else 0))
        with self.assertRaises(ValueError):
            list(blocks(T, T + DAY, [(T, x[:72])]))


if __name__ == "__main__":
    unittest.main()

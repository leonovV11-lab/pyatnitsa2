"""Matched before/after labels must never affect capital allocation."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_reclaim_study import simulate

T = origin("2026-12-22")
N = ("A-USDT", "B-USDT")


def prices():
    a = np.tile([100.0, 101.0, 99.0, 100.0, 1000.0, 100000.0], (DAY * 2, 2, 1))
    a[DAY - 3 : DAY, 0] = [100.0, 103.0, 99.0, 102.0, 5000.0, 500000.0]
    a[DAY : DAY + 3, 0] = [102.0, 102.0, 102.0, 102.0, 1000.0, 102000.0]
    a[DAY + 3 : DAY + 7, 0] = [97.0, 97.0, 97.0, 97.0, 1000.0, 97000.0]
    a[DAY + 7 : DAY + 12, 0] = [102.0, 102.0, 102.0, 102.0, 1000.0, 102000.0]
    a[DAY + 12 :, 0] = [110.0, 110.0, 110.0, 110.0, 1000.0, 110000.0]
    return a


def read(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(path, x, split):
    if split:
        seq = [(T, 6, x[: DAY + 6 + 83]), (T + 6, DAY - 6, x[6:])]
    else:
        seq = [(T, DAY, x)]
    return simulate(path, "recent", N, T, T + DAY, seq, "a" * 64, None)


class Reclaim(unittest.TestCase):
    def test_shared_control_and_match_within_one_symbol(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "left"
            a = run(p, prices(), False)
            b = run(Path(tmp) / "right", prices(), True)
            for key in ("accounts", "quality"):
                self.assertEqual(a[key], b[key])
            w = read(p / "watches.csv")
            self.assertEqual(len(w), 1)
            self.assertEqual((int(w[0]["drop"]), int(w[0]["returned"])), (T + 4, T + 8))
            self.assertEqual(a["primary"], "reclaim")
            self.assertEqual(a["quality"]["reclaim"], 1)
            self.assertEqual(a["quality"]["immediate"], 1)
            self.assertEqual(a["quality"]["paired"]["n"], 1)
            self.assertLess(a["accounts"]["immediate"]["net"], 0)
            self.assertGreater(a["accounts"]["reclaim"]["net"], 0)
            self.assertGreater(
                a["accounts"]["zero"]["net"], a["accounts"]["reclaim"]["net"]
            )
            self.assertEqual(a["accounts"]["reclaim"]["hit"], 0)
            self.assertRaises(ValueError, run, p, prices(), False)

    def test_no_dip_never_promotes_a_rally_after_the_fact(self):
        with TemporaryDirectory() as tmp:
            a = prices()
            a[DAY + 2 :, 0] = [110.0, 110.0, 110.0, 110.0, 1000.0, 110000.0]
            z = run(Path(tmp) / "run", a, True)
            self.assertEqual(z["quality"]["states"], {"no_drop": 1})
            self.assertEqual(z["accounts"]["reclaim"]["bought"], 0)
            self.assertGreater(z["accounts"]["immediate"]["net"], 0)
            self.assertEqual(z["quality"]["missed"]["won"], 1)

    def test_end_of_period_censors_undecided_origin(self):
        with TemporaryDirectory() as tmp:
            x = prices()
            x[:] = [100.0, 101.0, 99.0, 100.0, 1000.0, 100000.0]
            x[-4:-1, 1] = [100.0, 103.0, 99.0, 102.0, 5000.0, 500000.0]
            p = Path(tmp) / "run"
            a = run(p, x, False)
            self.assertEqual(a["quality"]["states"], {"censored": 1})
            self.assertEqual(a["accounts"]["immediate"]["bought"], 0)
            self.assertEqual(read(p / "isolated.csv")[0]["reason"], "censored")

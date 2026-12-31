"""Exercise simultaneous selection, clock continuity and mark-to-cash accounts."""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_day_study import file_hash
from research_launch_impulse_study import RECENT, Chunk, days_recent, simulate
from research_launch_okx_source import PIN
from research_launch_universe_cash import EVENT

NAMES = ("A-USDT", "B-USDT", "C-USDT")
T = origin("2026-12-22")


def blocks(n=DAY + 18):
    a = np.tile([100.0, 101.0, 99.0, 100.0, 1000.0, 100000.0], (DAY + n, len(NAMES), 1))
    a[DAY - 3 : DAY] = [100.0, 103.0, 99.0, 102.0, 5000.0, 500000.0]
    a[DAY:] = [102.0, 103.0, 101.0, 102.0, 1000.0, 102000.0]
    a[DAY + 2 :, 1] = [109.0, 110.0, 108.0, 109.0, 1000.0, 109000.0]
    return a


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Study(unittest.TestCase):
    def test_multi_asset_snapshot_one_account_and_final_partial_day(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "account"
            x = blocks()
            it = [
                Chunk(T, 80, x[: DAY + 80 + 72]),
                Chunk(T + 80, DAY + 18 - 80, x[80:]),
            ]
            out = simulate("recent", "a" * 64, NAMES, T, T + DAY + 18, it, p)
            self.assertEqual(json.loads((p / "summary.json").read_text()), out)
            for name, pin in out["sha256"].items():
                self.assertEqual(file_hash(p / name), pin)
            self.assertEqual((out["quality"]["slices"], out["pairs"]), (DAY + 18, 3))
            self.assertEqual(list(out["accounts"]), list(EVENT))
            a = out["accounts"]["early"]
            self.assertEqual(
                (a["bought"], a["won"], a["days"], a["peak"]), (2, 1, 1, 2)
            )
            self.assertGreater(a["net"], 0.0)
            self.assertLess(a["net"], 25.0)
            self.assertGreater(out["accounts"]["zero"]["net"], a["net"])
            self.assertEqual(a["hit"], 0)
            events = read(p / "events.csv")
            self.assertEqual(
                [e["decision"] for e in events], ["alert", "alert", "rank"]
            )
            days = [r for r in read(p / "days.csv") if r["policy"] == "early"]
            self.assertEqual([q["complete"] for q in days], ["1", "0"])
            self.assertEqual(len(read(p / "cuts.csv")), DAY + 18)
            self.assertEqual(len(read(p / "outcomes.csv")), 3)
            self.assertRaises(
                ValueError, simulate, "recent", "a" * 64, NAMES, T, T + DAY + 18, it, p
            )

    def test_flat_or_empty_market_includes_all_days(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "run"
            x = blocks(DAY * 2)
            x[:] = np.nan
            out = simulate(
                "recent", "0" * 64, NAMES, T, T + DAY * 2, [Chunk(T, DAY * 2, x)], p
            )
            self.assertEqual(out["accounts"]["early"]["flat"], 2)
            self.assertEqual(read(p / "events.csv"), [])
            self.assertEqual(read(p / "orders.csv"), [])
            self.assertEqual(out["quality"]["max_simultaneous"], 0)

    def test_gap_and_improper_future_data_fail_closed(self):
        with TemporaryDirectory() as tmp:
            x = blocks()
            for i, blocks_ in enumerate(
                (
                    [Chunk(T + 1, DAY + 17, x)],
                    [Chunk(T, DAY, x[: DAY * 2])],
                    [Chunk(T, DAY + 19, x)],
                )
            ):
                self.assertRaises(
                    ValueError,
                    simulate,
                    "recent",
                    "0" * 64,
                    NAMES,
                    T,
                    T + DAY + 18,
                    blocks_,
                    Path(tmp) / str(i),
                )

    def test_recent_data_uses_exact_calendar_and_hashes(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            base = p / "daily"
            base.mkdir()
            sha = {}
            self.assertEqual(RECENT, (T, T + 9 * DAY + 138))
            for dt in range(21, 32):
                k = f"daily/2026-12-{dt:02}.npz"
                n = DAY if dt < 31 else 138
                np.savez_compressed(p / k, bars=blocks()[:n], names=np.asarray(NAMES))
                sha[k] = file_hash(p / k)
            m = {
                "first_tick": T - DAY,
                "stop_tick": RECENT[1],
                "names": list(NAMES),
                "instruments_sha256": PIN,
                "sha256": sha,
                "right_exclusive": True,
            }
            q = days_recent(p, m, NAMES)
            self.assertEqual(q.shape, (DAY * 10 + 138, 3, 6))
            self.assertRaises(ValueError, days_recent, p, m, tuple(reversed(NAMES)))
            self.assertRaises(
                ValueError, days_recent, p, {**m, "stop_tick": RECENT[1] + 1}, NAMES
            )
            (base / "2026-12-26.npz").write_bytes(b"x")
            self.assertRaises(ValueError, days_recent, p, m, NAMES)

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_day_study import file_hash
from research_launch_diagnostic_study import simulate, verify

T = origin("2025-08-01")
NAMES = ("A-USDT", "B-USDT")


def mock():
    x = np.tile([100.0, 100.0, 100.0, 100.0, 1000.0, 100000.0], (DAY, 2, 1))
    x[50:, 0] = [140.0, 141.0, 140.0, 141.0, 1000.0, 141000.0]
    return x


def read(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Reset(unittest.TestCase):
    def test_multiple_separate_wallets_same_alert_continuity(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "results"
            prior = {"universe": "1" * 64, "impulse": "2" * 64, "data": "0" * 64}
            stream = [(T + i * DAY, mock()) for i in range(7)]
            hourly = {T + 36: [(0, 100.0, 100000.0, True)]}
            shock = {T + 40: [(0, 100.0, 100000.0, False), (1, 100.0, 100000.0, True)]}
            fills = [(T + 42, 0)]
            doc = simulate(
                p, NAMES, stream, hourly, shock, fills, prior, T, T + 7 * DAY
            )
            self.assertEqual(json.loads((p / "summary.json").read_bytes()), doc)
            self.assertEqual(doc["accounts"]["early"]["hit"], 1)
            self.assertEqual(doc["accounts"]["gate"]["bought"], 1)
            self.assertEqual(doc["accounts"]["old"]["bought"], 1)
            self.assertEqual(doc["accounts"]["old"]["hit"], 0)
            self.assertEqual(doc["accounts"]["early"]["flat"], 6)
            self.assertEqual(len(read(p / "days.csv")), 56)
            ms = read(p / "moves.csv")
            self.assertEqual(len(ms), 18)
            self.assertEqual(
                (ms[0]["year"], ms[0]["reset"]), (str(T + 42), str(T + 42))
            )
            self.assertEqual(len(read(p / "isolated.csv")), 2)
            self.assertGreater(float(read(p / "ceiling.csv")[0]["upper"]), 50)
            self.assertEqual(len(read(p / "ceiling.csv")), 7)
            self.assertTrue(all(r["start"] == "1000.0" for r in read(p / "days.csv")))
            self.assertRaises(
                ValueError,
                simulate,
                p,
                NAMES,
                stream,
                hourly,
                shock,
                fills,
                prior,
                T,
                T + 7 * DAY,
            )

    def test_changed_input_fails_before_selection(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            s = p / "summary.json"
            f = p / "events.csv"
            f.write_bytes(b"tick,decision\n")
            body = {
                "study": "impulse",
                "first_tick": origin("2025-07-01"),
                "stop_tick": origin("2026-07-01"),
                "previous_sha256": "1" * 64,
                "sha256": {"events.csv": file_hash(f)},
            }
            s.write_text(json.dumps(body), encoding="ascii")
            verify(p, file_hash(s), "1" * 64, "impulse", ["events.csv"])
            self.assertRaises(
                ValueError, verify, p, "3" * 64, "1" * 64, "impulse", ["events.csv"]
            )
            self.assertRaises(
                ValueError, verify, p, file_hash(s), "2" * 64, "impulse", ["events.csv"]
            )
            f.write_bytes(b"changed")
            self.assertRaises(
                ValueError, verify, p, file_hash(s), "1" * 64, "impulse", ["events.csv"]
            )

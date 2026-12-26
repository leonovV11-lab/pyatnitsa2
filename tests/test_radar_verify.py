import csv
import gzip
import json
import unittest
from array import array
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import research_radar_verify as audit
from research_radar_study import study
from tests.test_radar_forward import ToyPanel, bars


class SparsePanel(ToyPanel):
    def __init__(self):
        super().__init__()
        self.names = ("AUSDT", "XUSDT")

    def load(self, s):
        n = (29 + 7) * 1440
        x = bars(n)
        if s == "XUSDT":
            return x

        def spike(k):
            x[k : k + 9, :4] = 101.0

        # Warmup outcomes on different sides of the midnight cutoff.
        begin = 29 * 1440
        spike(begin - 50)
        spike(begin - 8)
        # One entry cancelled for inactivity, one forced writeoff, one late sale.
        spike(begin + 30)
        x[begin + 32, 4:] = 0
        spike(begin + 60)
        x[begin + 65] = np.nan
        spike(begin + 90)
        x[begin + 97 : begin + 102, 4:] = 0
        spike(begin + 120)
        x[begin + 124, 0] = 105
        # A late crossing where only the 3-minute arm is past the cutoff.
        spike(n - 13)
        return x


class VerifyTests(unittest.TestCase):
    def panel(self, fixture=None):
        folder = Path(self.enterContext(TemporaryDirectory())) / "study"
        obj = ToyPanel() if fixture is None else fixture
        with redirect_stdout(StringIO()):
            study(obj, folder)
        return obj, folder

    def test_full_fixture_one_independent_pass_and_callback(self):
        panel, root = self.panel()
        calls = []
        receipts = []
        original = panel.load

        def once(s):
            self.assertNotIn(s, calls)
            calls.append(s)
            x = original(s)
            x.setflags(write=False)
            return x

        def record(name, x):
            self.assertFalse(x.flags.writeable)
            receipts.append(name)

        panel.load = once
        report = audit.verify(panel, root, record=record)
        self.assertEqual(sorted(calls), sorted(panel.names))
        self.assertEqual(receipts, calls)
        self.assertEqual(report["observations"], 14)
        self.assertEqual(report["training_groups"], 56)
        self.assertEqual(report["paired"], 14)
        self.assertEqual(report["paths"], 42)
        self.assertEqual(report["accepted"], 14)
        self.assertEqual(report["warmup_observations"], 58)
        json.dumps(report, allow_nan=False)

    def test_delays_gaps_and_midnight(self):
        panel, root = self.panel(SparsePanel())
        report = audit.verify(panel, root)
        self.assertGreater(report["late_exits"], 0)
        self.assertGreater(report["matured_after_start"], 0)
        self.assertGreater(report["writeoffs"], 0)
        self.assertLess(report["paired"], report["observations"])

    def test_no_peers_and_no_events(self):
        for s in ("AUSDT", "XUSDT"):
            with self.subTest(symbol=s):
                p = ToyPanel()
                p.names = (s,)
                panel, root = self.panel(p)
                report = audit.verify(panel, root)
                self.assertEqual(report["without_peers"], report["observations"])
                self.assertEqual(report["accepted"], 0)

    def test_real_venues_reject_wrong_horizons_before_reading(self):
        panel = ToyPanel()
        for venue in ("binance", "bybit"):
            panel.venue = venue
            with self.subTest(venue=venue), self.assertRaises(ValueError):
                audit.verify(panel, Path("unused"))

    def test_tampered_journals_are_rejected_independently(self):
        panel, root = self.panel()
        for filename, key, value in (
            ("coverage.csv.gz", "crossed", "42"),
            ("assets.csv", "available", "1"),
            ("forecasts.csv.gz", "move", "1"),
            ("forecasts.csv.gz", "breadth", "0.123"),
            ("forecasts.csv.gz", "self_up", "False"),
            ("forecasts.csv.gz", "count", "0"),
            ("training.csv", "days", "35"),
            ("training.csv", "p_win", "0.4"),
            ("outcomes.csv.gz", "prompt_exit", "0"),
            ("outcomes.csv.gz", "actual_net", "0.5"),
            ("outcomes.csv.gz", "slow_state", "outside"),
        ):
            with self.subTest(filename=filename, key=key):
                p = root / filename
                raw = p.read_bytes()
                opener = gzip.open if filename.endswith(".gz") else open
                with opener(p, "rt", newline="", encoding="utf8") as f:
                    rows = list(csv.DictReader(f))
                self.assertNotEqual(rows[0][key], value)
                rows[0][key] = value
                with opener(p, "wt", newline="", encoding="utf8") as f:
                    writer = csv.DictWriter(f, list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    audit.verify(panel, root)
                p.write_bytes(raw)

    def test_future_training_table_with_consistent_exports_does_not_pass(self):
        panel, root = self.panel()
        for fn in ("training.csv", "forecasts.csv.gz"):
            p = root / fn
            opener = gzip.open if fn.endswith(".gz") else open
            with opener(p, "rt", newline="", encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                if int(r["count"]):
                    r["count"] = str(int(r["count"]) + 2)
            with opener(p, "wt", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        with self.assertRaises(ValueError):
            audit.verify(panel, root)

    def test_changed_raw_warmup_not_visible_in_later_prices(self):
        panel, root = self.panel()
        base = panel.load

        def changed(s):
            x = base(s)
            if s == "AUSDT":
                x[1440 + 67, 0] = 100.0
            return x

        panel.load = changed
        with self.assertRaises(ValueError):
            audit.verify(panel, root)

    def test_diagnostic_not_just_row_level(self):
        panel, root = self.panel()
        report = root / "summary.json"
        obj = json.loads(report.read_text(encoding="utf8"))
        obj["diagnostics"]["common"] += 1
        report.write_text(json.dumps(obj), encoding="utf8")
        with self.assertRaises(ValueError):
            audit.verify(panel, root)

    def test_inclusive_oldest_day_exclusive_today_and_equal_day_weights(self):
        history = {
            (1, 3): [array("d", [0.8]), 1],
            (2, 3): [array("d", [0.02]), 1],
            (29, 3): [array("d", [-0.01] * 9), 0],
            (30, 3): [array("d", [0.7] * 120), 120],
            (29, 4): [array("d", [0.9] * 40), 40],
        }
        model = audit._model(history, 30, 3)
        self.assertEqual((model["count"], model["days"]), (10, 2))
        self.assertAlmostEqual(model["mean"], 0.005)
        self.assertAlmostEqual(model["se"], 0.015)
        self.assertEqual(model["p_up"], 0.5)
        self.assertEqual(model["p_win"], 0.5)
        self.assertFalse(model["accepted"])
        self.assertEqual((model["q10"], model["q90"]), (-0.01, 0.02))

    def test_threshold_crossing_cooldown_and_initial_restart(self):
        x = bars(55)
        x[[15, 18, 21, 27], :4] = 102
        x[27, 5] = 15000
        data = np.zeros((55, 6), dtype=np.int32)
        rows, _, _ = audit._seen(x, data)
        self.assertEqual(rows["k"].tolist(), [15, 21, 27])
        self.assertEqual(rows["restart"].tolist(), [True, False, False])
        self.assertEqual(int(data[:, 4].sum()), 4)
        self.assertFalse(rows["elevated"][-1])
        x[27, 5] = 15001
        rows, _, _ = audit._seen(x, np.zeros_like(data))
        self.assertTrue(rows["elevated"][-1])

    def test_nine_minute_boundary_entry_tolerance_and_no_sale(self):
        x = bars(50)
        x[28, 0] = 100.25
        x[29, 0] = 100.25001
        x[33:, 4:] = 0
        events = np.zeros(2, dtype=audit.EVENT)
        events["k"] = [27, 39]
        events["ref"][:] = 100
        audit._paths(events, x, np.ones(50, bool), x[:, 5] > 0)
        names = [[audit.STATES[p["state"]] for p in row] for row in events["paths"]]
        self.assertEqual(names[0], ["writeoff", "outside", "writeoff"])
        self.assertEqual(names[1], ["inactive", "boundary", "boundary"])
        self.assertEqual(events["paths"][0, 0]["exit"], 50)

    def test_multiple_chunks_and_unequal_daily_frequencies(self):
        class MoreEvents(ToyPanel):
            def load(self, s):
                x = bars((29 + 7) * 1440)
                if s == "XUSDT":
                    return x
                for j, k in enumerate(range(40, len(x) - 14, 24)):
                    if s == "BUSDT" and j % 4 == 0:
                        continue
                    x[k : k + 9, :4] = 101.0
                    x[k, 5] = 15000 + (j % 3)
                    x[k + 7, 0] = (102.5, 100.9, 101.0)[j % 3]
                return x

        panel, root = self.panel(MoreEvents())
        result = audit.verify(panel, root)
        self.assertGreater(result["scored"], 512)
        self.assertEqual(result["actual_fills"], result["observations"])

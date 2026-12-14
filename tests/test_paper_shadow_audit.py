import sqlite3
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from paper_shadow_audit import MODEL, read_snapshot, summarize, utc_timestamp


class PaperShadowAuditTests(unittest.TestCase):
    def setUp(self):
        self.start = date(2026, 12, 14)
        self.end = date(2026, 12, 16)
        self.first = utc_timestamp(self.start)
        self.cutoff = utc_timestamp(self.end)

    def test_future_outcomes_are_excluded_and_missing_isnt_zero(self):
        t = self.first
        rows = [
            (t, "no_quote", None, None, None),
            (t + 1, "learning", 100, t + 7201, 0.02),
            (t + 2, "learning", 100, t + 7202, 0.04),
            (t + 3, "learning", 100, t + 7700, None),
            (t + 4, "learning", 100, None, None),
            (t + 5, "learning", 100, t + 60, 0.80),
            (t + 86400, "learning", 100, t + 93600, -0.01),
            (self.cutoff - 200, "learning", 100, self.cutoff + 7000, 0.99),
        ]
        report = summarize(rows, self.start, self.end)
        self.assertEqual(report["equal_day_weight_mean_markout_pct"], 1.0)
        self.assertEqual(report["counts"], {
            "observed": 8, "no_entry_quote": 1, "not_due": 1, "overdue": 1,
            "invalid": 1, "missing_exit": 1, "usable_markouts": 3,
        })
        self.assertFalse(report["daily_target_assessed"])

    def test_readonly_snapshot_scopes_model_and_dates(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "shadow sample.sqlite3"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE early_observations (model, symbol, boundary, observed,"
                           "decision, entry, settled, net)")
                db.executemany("INSERT INTO early_observations VALUES (?,?,?,?,?,?,?,?)", [
                    (model, "DEMO/USDT", n, observed, "learning", None, None, None)
                    for n, (model, observed) in enumerate((
                        (MODEL, self.first), (MODEL, self.cutoff), ("other", self.first)))
                ])
            before = path.read_bytes()
            self.assertEqual(len(read_snapshot(path, self.start, self.end)), 1)
            self.assertEqual(path.read_bytes(), before)
            sidecar = Path(str(path) + "-wal")
            sidecar.touch()
            with self.assertRaisesRegex(ValueError, "standalone SQLite backup"):
                read_snapshot(path, self.start, self.end)

    def test_empty_snapshot_does_not_claim_zero_return(self):
        report = summarize([], self.start, self.end)
        self.assertIsNone(report["equal_day_weight_mean_markout_pct"])
        self.assertEqual(report["days_with_measured_outcomes"], 0)

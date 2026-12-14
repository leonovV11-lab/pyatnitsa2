import json
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from paper_daily_audit import audit, load_equity


class PaperDailyAuditTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def series(self, data, name="equity.csv"):
        path = self.directory / name
        path.write_text("date,equity\n" + data, encoding="utf-8")
        return path

    def test_exact_target_counts_and_large_up_day_does_not_hide_loss(self):
        rows = load_equity(self.series("2026-01-01,100\n2026-01-02,110\n2026-01-03,88\n"))
        result = audit(rows, Decimal(10))
        self.assertEqual(result["target_hit_days"], 1)
        self.assertEqual(result["losing_days"], 1)
        self.assertEqual(result["net_return_pct"], "-12.000000")
        self.assertEqual(result["max_drawdown_daily_close_pct"], "20.000000")

    def test_missing_duplicate_unordered_or_invalid_records_are_rejected(self):
        for row in ("2026-01-03,120", "2026-01-01,120", "2025-12-31,120",
                    "2026-01-02,NaN", "2026-01-02,0", "2026-01-02,120,extra"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                load_equity(self.series(f"2026-01-01,100\n{row}\n"))

    def test_cli_compares_matching_periods_and_rejects_mismatches(self):
        first = self.series("2026-01-01,100\n2026-01-02,110\n")
        second = self.series("2026-01-01,100\n2026-01-02,100\n", "second.csv")
        command = [sys.executable, "-m", "paper_daily_audit", str(first), str(second)]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual([x["target_hit_days"] for x in json.loads(result.stdout)["reports"]], [1, 0])
        self.series("2026-01-01,120\n2026-01-02,150\n", second.name)
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("identical UTC dates and starting equity", result.stderr)

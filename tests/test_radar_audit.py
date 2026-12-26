import csv
import gzip
import tempfile
from pathlib import Path
from unittest import TestCase

from research_pressure_study import checksums, write_json
from research_radar_audit import check_accounts
from research_radar_study import study
from research_radar_verify import verify
from tests.test_radar_forward import ToyPanel


class Accounting(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "study"
        self.market = ToyPanel()
        study(self.market, self.root)

    def check(self):
        return check_accounts(self.market, self.root, verify)

    def corrupt(self, relative, key, replacement):
        path = self.root / relative
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        rows[0][key] = replacement
        with opener(path, "wt", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        # Update hashes as well. Arithmetic, not just a checksum, must catch it.
        write_json(self.root / "hashes.json", checksums(self.root))

    def test_account_life(self):
        a = self.check()
        for p in a["accounts"].values():
            self.assertEqual(p["marks"], 10081)
            self.assertEqual(p["purchases"], 14)
            self.assertLess(p["max_error"], 1e-7)

    def test_false_status(self):
        self.corrupt("outcomes.csv.gz", "primary", "held")
        with self.assertRaises(ValueError):
            self.check()

    def test_wrong_week_start(self):
        self.corrupt("ungated/weeks.csv", "start_nav", "950.0")
        with self.assertRaises(ValueError):
            self.check()

    def test_invented_price(self):
        self.corrupt("primary/trades.csv", "sell_mid", "105.0")
        with self.assertRaises(ValueError):
            self.check()

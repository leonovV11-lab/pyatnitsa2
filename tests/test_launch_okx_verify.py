"""Detect shifted, substituted and self-referential historical neighbours."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_launch_okx_study import inputs

from research_launch_okx_source import START
from research_launch_okx_study import export, replay
from research_launch_okx_verify import audit, selection, verify


class Integrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = replay(*inputs())

    def test_full_history_and_unlabelled_tail(self):
        x = self.r.scores
        info = audit(x, self.r.history, START, START + 288)
        self.assertEqual(info["matches"], 42 * 24 * 3)
        self.assertEqual(info["checked"], 24 * 3)
        rows = list(
            selection({**x, "names": self.r.names}, START, START + 288, START + 288)
        )
        self.assertEqual(len(rows), 72)
        self.assertEqual(rows[0]["symbol"], "A-USDT")
        self.assertEqual(rows[-1]["change"], "")
        self.assertEqual(rows[-1]["status"], "censored")

    def test_changed_nearest_even_identical_return_is_detected(self):
        x = self.r.scores
        for k in ("symbols", "times", "expected", "rank", "high", "change", "net"):
            a = x[k].copy()
            a[0] += 1
            with self.subTest(k=k):
                self.assertRaises(
                    ValueError, audit, {**x, k: a}, self.r.history, START, START + 288
                )

    def test_every_result_hash_checked_export_is_exclusive(self):
        with TemporaryDirectory() as t:
            p = Path(t) / "out"
            dest = Path(t) / "scores.csv"
            export(p, self.r, {"market": {}})
            verify(p, date="2026-12-15", out=dest)
            self.assertEqual(len(dest.read_text().splitlines()), 73)
            self.assertRaises(FileExistsError, verify, p, date="2026-12-15", out=dest)
            self.assertRaises(ValueError, verify, p, date="2026-12-14", out=dest)
            (p / "orders.csv").write_bytes(b"no")
            self.assertRaises(ValueError, verify, p)

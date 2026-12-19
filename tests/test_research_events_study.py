"""Selection stays separate from the held-out listing exchange."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from test_research_events_cash import change
from test_research_events_data import START, listing

from research_events_data import STAGES, WEEK, save, spec
from research_events_study import (
    development,
    diagnostic,
    final_test,
    frozen_choice,
    selection,
    short_list,
    validate,
)


def sample(root, stage, source="binance", prefix=None):
    prefix = prefix or (
        {"development": "DEV", "validation": "VAL", "test": "ALT"}[stage] if source == "binance" else "COIN"
    )
    start = STAGES[stage][0]
    items = [listing(prefix + str(i), first=start + i * WEEK) for i in range(12)]
    save(root / f"{source}-{stage}.json", items, stage, source, "a" * 64)


class StudyTest(unittest.TestCase):
    def test_ceiling_counts_all_weeks(self):
        d = diagnostic([change(110), listing("BBB", shift=167)], START, 3)
        self.assertEqual(d["empty"], 2)
        self.assertEqual(d["no_window"], 2)
        self.assertEqual(d["hits"], 1)
        self.assertGreater(d["factors"][0], 1.05)
        for f in d["factors"][1:]:
            self.assertEqual(f, 1.0)

    def test_hindsight_cannot_buy_same_name_twice(self):
        a = change(104)
        x = a.x.copy()
        x[12] = x[6]
        d = diagnostic([replace(a, x=x)], START, 1)
        self.assertEqual(d["hits"], 0)
        self.assertGreater(d["factors"][0], 1.02)
        x = a.x.copy()
        x[4:] = float("nan")
        d = diagnostic([replace(a, x=x)], START, 1)
        self.assertEqual(d["no_window"], 1)
        self.assertEqual(d["no_entry"], 0)
        pair = [change(104), change(104, symbol="BBB", shift=7)]
        self.assertEqual(diagnostic(pair, START, 1)["hits"], 1)

    def test_reject_empty_or_out_of_scope_study(self):
        with self.assertRaises(ValueError):
            short_list([])
        with self.assertRaises(ValueError):
            selection("test", [])
        with self.assertRaises(ValueError):
            selection("development", [])

    def test_all_phases_and_tamper_checks(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            run = root / "run"
            sample(root, "development")
            rules = [spec(), replace(spec(), hold=6), replace(spec(), seats=2)]
            with patch("research_events_study.grid", return_value=rules):
                development(root, run)
                self.assertFalse((run / "final.json").exists())
                self.assertTrue((run / "short-list-lock.json").exists())
                with self.assertRaises(FileExistsError):
                    development(root, run)
                sample(root, "validation", prefix="DEV")
                with self.assertRaises(ValueError):
                    validate(root, run)
                (root / "binance-validation.json").unlink()
                sample(root, "validation")
                validate(root, run)
                self.assertIn(frozen_choice(root, run), rules)
                for file in ("train-results.json", "choice.json", "protocol.json", "validation.json"):
                    f = run / file
                    b = f.read_bytes()
                    f.write_text("{}", "utf8")
                    with self.assertRaises((ValueError, KeyError)):
                        frozen_choice(root, run)
                    f.write_bytes(b)
                self.assertFalse((run / "final.json").exists())
                sample(root, "test")
                sample(root, "test", "bybit")
                (root / "prior.json").write_text("[]", "utf8")
                with self.assertRaises(ValueError):
                    final_test(root, run)
                old = [k + str(i) for k in ("DEV", "VAL") for i in range(12)] + ["COIN0", "COIN1"]
                (root / "prior.json").write_text(json.dumps(old), "utf8")
                final_test(root, run)
                result = json.loads((run / "final.json").read_bytes())
                self.assertEqual(result["ledgers"]["base"]["summary"]["n"], 100)
                self.assertEqual(result["secondary"]["fresh"]["summary"]["trades"], 10)
                self.assertEqual(result["ledgers"]["base"]["summary"]["trades"], 12)
                self.assertEqual(result["secondary"]["m0"]["summary"]["trades"], 0)
                self.assertEqual(result["diagnostic"]["empty"], 88)

"""An evaluation must not choose weights using outcomes that appear later in the same week."""

import json
import tempfile
import unittest
from contextlib import chdir
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_research_options_data import market, surface

import research_options_study as study
from research_options_policy import NEIGHBORS, WEEK, N, Record


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.p = market(weeks=30)
        self.v = surface(self.p)

    def test_outcome_enters_history_only_on_the_following_monday(self):
        p, v = self.p, self.v
        early = study.series(p, v, [])
        x = p.x.copy()
        q = 112 + 24 * 7
        x[q + 6, :, :6] *= 0.07
        x[q + 6, :, 7] *= 0.07
        late = study.series(replace(p, x=x), v, [])
        for mode, rows in early["choices"].items():
            for i, row in enumerate(rows):
                self.assertTrue(all(t < row["stamp"] for t in row["neighbors"]))
                if i < NEIGHBORS:
                    self.assertFalse(row["desired"])
                if i <= 24:
                    self.assertEqual(row, late["choices"][mode][i])
        self.assertNotEqual(early["labels"][24], late["labels"][24])
        self.assertNotEqual(
            early["choices"]["index"][25]["scores"],
            late["choices"]["index"][25]["scores"],
        )

    def test_initial_training_records_are_not_mutated(self):
        p = market(weeks=4)
        months = []
        for i in range(-104, 0):
            r = Record(p.first + i * WEEK, np.zeros(10), np.full((2, N), 0.09))
            months.append((r, r))
        a = study.series(p, self.v, months)
        self.assertEqual(len(months), 104)
        self.assertEqual(len(a["choices"]["index"][0]["neighbors"]), 24)
        self.assertTrue(a["choices"]["index"][0]["desired"])
        self.assertEqual(a["choices"]["index"][0]["chosen"], [0, 1])
        self.assertLessEqual(max(a["choices"]["index"][0]["desired"].values()), 0.5)
        with self.assertRaises(ValueError):
            study.series(p, self.v, months[:-1])

    def test_ledger_keeps_idle_weeks_and_correct_clock(self):
        a = study.evaluate(self.p, self.v, [])
        self.assertEqual(len(a["secondary"]), 10)
        self.assertEqual(a["block_weeks"], 30)
        self.assertEqual(len(a["labels"]), 30)
        self.assertLessEqual(a["hindsight"]["base"], 30)
        for key, b in {**a["ledgers"], **a["secondary"]}.items():
            self.assertEqual(len(b["weeks"]), 30)
            self.assertEqual(len(b["daily"]), 210)
            self.assertGreaterEqual(b["summary"]["idle"], 24)
            for trade in b["trades"]:
                if not key.startswith("settled"):
                    self.assertTrue(
                        all(
                            (q["signal"] - self.p.first) % WEEK == 0
                            for q in trade["buys"]
                        )
                    )
                self.assertLess(trade["entry"], trade["exit"])
                self.assertLess(trade["exit"], self.p.first + 30 * WEEK)

    def test_relative_data_path_from_study_folder(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(
                study, "verified", side_effect=lambda f: f.resolve().as_posix()
            ),
        ):
            base = Path(d)
            folder = base / "options" / "data"
            folder.mkdir(parents=True)
            expected = study.protocol(folder)
            with chdir(folder.parent):
                self.assertEqual(study.protocol(Path("data")), expected)

    def test_frozen_protocol_and_data_integrity(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "verified", return_value="fixed"),
        ):
            r = Path(d)
            study.register(r, r)
            with self.assertRaises(FileExistsError):
                study.register(r, r)
            with self.assertRaises(ValueError):
                study.run(r, r, "other")
            with (
                patch.object(study, "verified", return_value="different"),
                self.assertRaises(ValueError),
            ):
                study.run(r, r, "bitget")
            with (
                patch.object(study, "sample", return_value=self.p),
                patch.object(study, "load_index", return_value=self.v),
                patch.object(study, "seed", return_value=[]),
            ):
                study.run(r, r, "bitget")
                with self.assertRaises(FileExistsError):
                    study.run(r, r, "bitget")
                f = r / "bitget.json"
                a = json.loads(f.read_bytes())
                self.assertEqual(a["market"], "bitget")
                self.assertEqual(a["primary"], "index")
                with self.assertRaises(ValueError):
                    (r / "lock.json").write_bytes(b"{}")
                    study.run(r, r, "kucoin")

"""Only one frozen finalist may be evaluated on the reserved interval."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_research_barrier_data import fixture

import research_barrier_study as study
from research_barrier_data import save, snapshots
from research_barrier_mix import Basket
from research_relay_grid import FIELDS
from research_relay_study import digest, write


class LockTest(unittest.TestCase):
    def test_hash_and_section(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i in [6, 7]:
                file = root / f"okx{i}.npz"
                save(fixture(), file)
                write(file.with_suffix(".json"), {"sha": digest(file)})
            self.assertEqual(len(snapshots(root, "test")), 2)
            with self.assertRaises(ValueError):
                snapshots(root, "unused")
            (root / "okx6.npz").write_bytes(b"edited")
            with self.assertRaises(ValueError):
                snapshots(root, "test")

    def test_reject_search_on_other_calendars(self):
        p = fixture()
        with self.assertRaises(ValueError):
            study.short_list(np.empty(10, dtype=FIELDS), study.joined([p]), [p])

    def test_reject_edited_protocol_or_choices(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "snapshots", return_value={}),
            patch.object(study, "load", return_value=[fixture()]),
        ):
            run = Path(d)
            write(run / "protocol.json", study.protocol(run))
            basket = Basket("single", (12,))
            doc = {"finalists": [basket.describe()]}
            write(run / "train-results.json", doc)
            write(run / "short-list-lock.json", {"digest": digest(run / "train-results.json")})
            study.validate(run, run)
            self.assertEqual(study.frozen_choice(run, run), basket)
            study.final_test(run, run)
            self.assertTrue((run / "final.json").is_file())
            with self.assertRaises(FileExistsError):
                study.final_test(run, run)
            for name in ("protocol", "train-results", "validation", "choice", "short-list-lock"):
                f = run / (name + ".json")
                original = f.read_bytes()
                f.write_bytes(b"{}")
                with self.assertRaises((ValueError, KeyError)):
                    study.frozen_choice(run, run)
                f.write_bytes(original)

    def test_duplicates_block_selection(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "snapshots", return_value={}),
            patch.object(study, "load") as reader,
        ):
            run = Path(d)
            write(run / "protocol.json", study.protocol(run))
            item = Basket("single", (7,)).describe()
            write(run / "train-results.json", {"finalists": [item, item]})
            write(run / "short-list-lock.json", {"digest": digest(run / "train-results.json")})
            with self.assertRaises(ValueError):
                study.validate(run, run)
            reader.assert_not_called()

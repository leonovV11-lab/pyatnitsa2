"""Protocol and data locks, no training updates from the reserved panel, seeded controls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_research_breadth_data import fixture

import research_breadth_study as study
from research_breadth_model import HORIZONS, Rolling
from research_breadth_search import Portfolio, week
from research_relay_study import digest, write


class StudyTest(unittest.TestCase):
    def test_similar_volume_permutation_consistent_and_causal(self):
        p = fixture()
        z = week(p, 0, Rolling().before(p.first), "all")
        buckets = study.strata(p, 0, z)
        first = study.shuffled(z, buckets, np.random.default_rng(479))
        other = study.shuffled(z, buckets, np.random.default_rng(479))
        self.assertEqual(z.regimes, first.regimes)
        for h in HORIZONS:
            np.testing.assert_array_equal(z.orders[h] > 0, first.orders[h] > 0)
            np.testing.assert_array_equal(first.orders[h], other.orders[h])
            for t, groups in enumerate(buckets):
                for group in groups:
                    old = np.isin(z.orders[h][t], group)
                    new = np.isin(first.orders[h][t], group)
                    np.testing.assert_array_equal(old, new)
        self.assertTrue(any(np.any(z.orders[h] != first.orders[h]) for h in HORIZONS))

    def test_future_composition_does_not_change_earlier_placebos(self):
        p = fixture()
        z = week(p, 0, Rolling().before(p.first), "all")
        buckets = study.strata(p, 0, z)
        first = study.controls(z, buckets, study.generators())
        other = study.controls(z, [buckets[0]] + [[] for _ in buckets[1:]], study.generators())
        for a, b in zip(first, other, strict=True):
            for h in HORIZONS:
                np.testing.assert_array_equal(a.orders[h][0], b.orders[h][0])

    def test_period_and_hash_guards(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "manifest", return_value={}),
            patch.object(study, "walk") as runner,
        ):
            run = Path(d)
            write(run / "protocol.json", study.protocol(run))
            p = fixture()
            a = week(p, 0, Rolling().before(p.first), "core")
            runner.side_effect = lambda *args: iter(
                (p, i, {"core": a, "all": a, "reserved": a}) for i in range(4)
            )
            pick = Portfolio("single", (0,))
            write(run / "train-results.json", {"finalists": [pick.describe()]})
            write(run / "short-list-lock.json", {"digest": digest(run / "train-results.json")})
            study.validate(run, run)
            self.assertEqual(study.frozen_choice(run, run), pick)
            with patch.object(study, "CONTROLS", 3):
                with self.assertRaises(ValueError):
                    study.final_test(run, run)
                held = week(p, 0, Rolling().before(p.first), "reserved")
                runner.side_effect = lambda *args: iter(
                    (p, i, {"core": a, "all": a, "reserved": held}) for i in range(4)
                )
                study.final_test(run, run)
            self.assertTrue((run / "final.json").is_file())
            for key in ("choice", "validation", "train-results", "protocol", "short-list-lock"):
                f = run / (key + ".json")
                old = f.read_bytes()
                f.write_bytes(b"{}")
                with self.assertRaises((ValueError, KeyError)):
                    study.frozen_choice(run, run)
                f.write_bytes(old)

    def test_only_named_periods_and_fresh_runs(self):
        with self.assertRaises(ValueError):
            next(study.walk(Path("."), "warm"))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write(root / "protocol.json", {})
            with self.assertRaises(FileExistsError):
                study.development(root, root)

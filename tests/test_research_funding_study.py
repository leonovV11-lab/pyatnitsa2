"""Separate funding experiment. Check locks, scope, matched controls and the week denominator."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import chdir
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_research_funding_data import sample
from test_research_funding_signals import tape

import research_funding_study as study
from research_breadth_data import HISTORY, Frame
from research_breadth_search import History, Portfolio
from research_funding_signals import describe
from research_relay_study import digest, write


class StudyTest(unittest.TestCase):
    def test_training_is_isolated_and_stages_are_explicit(self):
        p, r = tape()
        self.assertEqual(set(study.targets(p, 0, r, None)), {"core"})
        q = study.targets(p, 0, r, np.full_like(r, np.nan))
        self.assertEqual(
            set(q), {"core", "reserved", "all", "matched", "opposite", "spot", "late"}
        )
        self.assertFalse(q["late"].valid.any())
        self.assertGreater(int(q["all"].valid.sum()), 0)
        self.assertEqual(
            q["core"].valid.sum() + q["reserved"].valid.sum(), q["all"].valid.sum()
        )
        for stage in ("warm", "holdout", "all"):
            with self.assertRaises(ValueError):
                next(study.walk(Path("."), stage))
        with self.assertRaises(ValueError):
            study.choose(History(1), np.array([0, 1]))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write(root / "protocol.json", {})
            with self.assertRaises(FileExistsError):
                study.development(root, root)

    def test_identity_calendar_and_hash_guards(self):
        p, _ = tape()
        r = sample()
        with (
            patch.object(study, "load", return_value=r),
            patch.object(study, "load_spot", return_value=p),
        ):
            with self.assertRaises(ValueError):
                next(study.walk(Path("."), "development"))
            short = replace(p, names=r.names, x=p.x[:, :4])
            with (
                patch.object(study, "load_spot", return_value=short),
                self.assertRaises(ValueError),
            ):
                next(study.walk(Path("."), "development"))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "funding/data"
            root.mkdir(parents=True)
            data = Path(d) / "breadth/data"
            data.mkdir(parents=True)
            for i in [2, 3, 4]:
                for f in (data / f"history{i}.npz", root / f"rates{i}.npz"):
                    f.write_bytes(b"fixture")
                    write(f.with_suffix(".json"), {"sha": digest(f)})
            snap = study.manifest(root, "development")
            self.assertEqual(len(snap), 6)
            with chdir(root.parent):
                self.assertEqual(study.manifest(Path("data"), "development"), snap)
            f = data / "history3.npz"
            f.write_bytes(b"new")
            with self.assertRaises(ValueError):
                study.manifest(root, "development")
            f.write_bytes(b"fixture")
            (root / "rates4.npz").write_bytes(b"new")
            with self.assertRaises(ValueError):
                study.manifest(root, "development")

    def test_block_differences_include_idle_weeks_and_preserve_pairing(self):
        def book(r):
            return {
                "weeks": [{"start": i * 604800, "ratio": x} for i, x in enumerate(r)]
            }

        slow = book([0.0] * 12)
        fast = book([0.0, 0.0, 0.0, 0.2] * 3)
        last = study.paired(book([0.0] * 153 + [0.20]), book([0.0] * 154))
        self.assertAlmostEqual(last["difference"], 1.2 ** (1 / 154) - 1)
        self.assertGreater(last["quartet"][-1], 0)
        same = study.paired(fast, fast)
        self.assertEqual(same["difference"], 0)
        self.assertEqual(same["quartet"], [0.0, 0.0, 0.0])
        delta = study.paired(fast, slow)
        self.assertAlmostEqual(delta["difference"], 1.2**0.25 - 1)
        self.assertEqual(delta, study.paired(fast, slow))
        np.testing.assert_allclose(delta["quartet"], [delta["difference"]] * 3)
        wrong = book([0.1] * 12)
        wrong["weeks"][5]["start"] += 1
        with self.assertRaises(ValueError):
            study.paired(wrong, fast)
        with self.assertRaises(ValueError):
            study.paired(fast, book([0.01] * 11))

    def test_permutation_reports_effective_change_not_number_of_controls(self):
        p, r = tape()
        z = study.targets(p, 0, r, None)["core"]
        b = Portfolio("single", (2,))
        marked = study.identities(b, z)
        self.assertGreater(len(marked), 0)
        self.assertEqual(study.exchanged(marked, marked), 0)
        other = set(marked)
        a, t, i = other.pop()
        other.add((a, t, i + 999))
        self.assertEqual(study.exchanged(marked, other), 1)
        with self.assertRaises(ValueError):
            study.exchanged(marked, set())

    def test_frozen_winner_and_controls_keep_all_weeks(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "manifest", return_value={}),
            patch.object(study, "walk") as runner,
        ):
            run = Path(d)
            p, r = tape()
            x = np.concatenate([p.x[:HISTORY], np.tile(p.x[HISTORY:], (4, 1, 1))])
            q = Frame(p.first, p.names, x)
            runner.side_effect = lambda *args: iter(
                (q, i, study.targets(q, i, r, r), {}) for i in range(4)
            )
            pick = Portfolio("single", (0,))
            write(run / "protocol.json", study.protocol(run))
            write(run / "train-results.json", {"finalists": [describe(pick)]})
            write(
                run / "short-list-lock.json",
                {"digest": digest(run / "train-results.json")},
            )
            study.validate(run, run)
            self.assertEqual(study.frozen_choice(run, run), pick)
            study.final_test(run, run)
            out = json.loads((run / "final.json").read_bytes())
            self.assertEqual(out["bundle"], describe(pick))
            self.assertEqual(len(out["placebo"]), 99)
            self.assertEqual(len(out["replacements"]), 99)
            self.assertGreater(out["opportunities"], 0)
            self.assertLessEqual(max(out["replacements"]), out["opportunities"])
            self.assertEqual(
                set(out["sensitivity"]), {"spot", "opposite", "late", "matched"}
            )
            self.assertEqual(len(out["subsets"]), 6)
            for pair in out["subsets"].values():
                for ledger in pair.values():
                    self.assertEqual(len(ledger["daily"]), 4 * 7)
                    self.assertEqual(len(ledger["weeks"]), 4)
            self.assertEqual(out["subsets"]["opposite"]["base"]["summary"]["trades"], 0)
            for key in (
                "choice",
                "validation",
                "train-results",
                "protocol",
                "short-list-lock",
            ):
                f = run / (key + ".json")
                old = f.read_bytes()
                f.write_bytes(b"{}")
                with self.assertRaises((ValueError, KeyError)):
                    study.frozen_choice(run, run)
                f.write_bytes(old)

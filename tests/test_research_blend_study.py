"""Prespecified common dates, independent training slice fingerprint and weight lock."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import research_blend_study as study
from research_blend_grid import UNIT


def path(n=100, change=0.01):
    nav = 1000.0
    rows = []
    for i in range(n):
        rows.append(
            {
                "start": study.START + i * study.WEEK,
                "ratio": change,
                "hit": change >= 0.05,
                "start_nav": nav,
                "end_nav": nav * (1 + change),
                "net": nav * change,
                "stale": 0,
                "lost": 0,
            }
        )
        nav *= 1 + change
    return {"weeks": rows}


def sample():
    return {
        k: {case: path(100, 0.01 * (i + 1)) for case in ("base", "stress")}
        for i, k in enumerate(study.FILES)
    }


class TestCommon(unittest.TestCase):
    def test_require_complete_cash_calendar_and_two_cost_settings(self):
        src = sample()
        p = study.panel(src, 0, 52)
        self.assertEqual(p.returns.shape, (2, 11, 52))
        self.assertEqual(list(p.returns[0, -1]), [0] * 52)
        first = next(iter(src))
        src[first]["base"]["weeks"][0]["lost"] = 1
        self.assertTrue(study.panel(src, 0, 52).bad[0, 0, 0])
        src[first]["base"]["weeks"][0]["net"] = 0
        with self.assertRaises(ValueError):
            study.panel(src, 0, 52)
        bad = sample()
        bad[first]["stress"]["weeks"].pop(4)
        with self.assertRaises(ValueError):
            study.panel(bad, 0, 52)
        bad = sample()
        bad[first]["stress"]["weeks"][1]["start"] = study.START
        with self.assertRaises(ValueError):
            study.panel(bad, 0, 52)
        with self.assertRaises(ValueError):
            study.panel({}, 0, 52)

    def test_no_influence_from_late_weeks_on_weight_search(self):
        src = sample()
        with patch.object(study, "books", return_value=src):
            left = study.inputs(Path("."), False)
            first = next(iter(src))
            src[first]["base"]["weeks"][-1]["ratio"] = 0.09
            after = study.inputs(Path("."), False)
            self.assertEqual(study.signature(left), study.signature(after))
            with self.assertRaises(ValueError):
                study.inputs(Path("."), True)
        x = study.panel(sample(), 52, 100)
        self.assertEqual(x.shape, (11, 48))
        self.assertEqual(x.returns[1, 0, 0], UNIT // 100)

    def test_locked_allocation_and_diagnostics_do_not_use_a_different_grid(self):
        src = sample()
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "books", return_value=src),
            patch.object(study, "STEPS", 10),
        ):
            root = Path(d)
            study.develop(root, root)
            with self.assertRaises(FileExistsError):
                study.develop(root, root)
            study.test(root, root)
            r = json.loads((root / "final.json").read_bytes())
            self.assertEqual(r["winner"]["base"]["hits"], 48)
            self.assertEqual(r["winner"]["stress"]["n"], 48)
            self.assertEqual(r["ceiling"]["base"]["possible"], 100)
            self.assertEqual(r["weights"], [0] * 9 + [10, 0])
            self.assertEqual(r["wallet"]["base"]["hits"], 0)
            for key in ("choice", "lock", "protocol"):
                f = root / (key + ".json")
                old = f.read_bytes()
                f.write_bytes(b"{}")
                with self.assertRaises((ValueError, KeyError)):
                    study.locked(root, root)
                f.write_bytes(old)
            src[next(iter(src))]["base"]["weeks"][0]["lost"] = 1
            with self.assertRaises(ValueError):
                study.locked(root, root)

    def test_cannot_inflate_success_by_deleting_idle_weeks(self):
        src = sample()
        src[next(iter(src))]["base"] = path(change=0.0)
        x = study.panel(src, 0, 100)
        np.testing.assert_array_equal(x.returns[0, 0], np.zeros(100))
        with self.assertRaises(ValueError):
            study.panel(src, 0, 101)

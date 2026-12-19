"""Future quotes cannot change prior choices. Placebos never compete with the main rule."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from test_research_options_data import market

import research_pairwise_study as study
from research_experts_data import WARM
from research_joint_data import TEST
from research_pairwise_book import inputs
from research_pairwise_data import START
from research_pairwise_model import MODES


class Selection(unittest.TestCase):
    def setUp(self):
        self.test = market(n=12, weeks=5, first=TEST)
        self.learn = market(n=12, weeks=104, first=START)

    def test_choice_before_next_return_and_identical_control_dates(self):
        past = study.seed(self.learn, 2)
        a = study.evaluate(self.test, past)
        self.assertEqual(len(a["rows"]), 5)
        self.assertEqual(len(a["secondary"]), 2 * (len(MODES) - 1))
        self.assertEqual(len(a["placebo"]), 2)
        self.assertEqual(a["development"]["pairs"], 104 * 66)
        self.assertEqual(a["ledgers"]["base"]["summary"]["n"], 5)
        x = self.test.x.copy()
        x[WARM + 14 :, :, :6] *= 0.3
        x[WARM + 14 :, :, 7] *= 0.3
        p = replace(self.test, x=x)
        rows = study.predict(p, inputs(p), past)[0]
        for r, s in zip(a["rows"][:3], rows[:3], strict=True):
            self.assertEqual(r["chosen"], s["chosen"])
            self.assertEqual(r["ranking"], s["ranking"])
            self.assertEqual(r["forecast"], s["forecast"])
        self.assertNotEqual(a["rows"][2]["net"], rows[2]["net"])
        self.assertEqual(len(past), 104)
        with self.assertRaises(ValueError):
            study.evaluate(p, past[:-1])

    def test_control_count_does_not_change_trades(self):
        past = study.seed(self.learn, 0)
        a = study.evaluate(self.test, past)
        alt = study.evaluate(self.test, study.seed(self.learn, 2))
        self.assertEqual(a["ledgers"], alt["ledgers"])
        self.assertEqual(a["secondary"], alt["secondary"])
        self.assertFalse(a["placebo"])

    def test_reporting_preserves_uncapped_returns_and_ignores_ranking_order(self):
        x = self.test.x.copy()
        x[WARM + 6, :, :6] *= 3
        x[WARM + 6, :, 7] *= 3
        p = replace(self.test, x=x)
        rows = study.predict(p, inputs(p), study.seed(self.learn, 0))[0]
        self.assertGreater(max(rows[0]["net"]), 1.0)
        self.assertEqual(max(rows[0]["training"]), 0.25)
        altered = np.array([[[1, 2, -1, -1]], [[2, 1, -1, -1]], [[3, 1, -1, -1]]])
        self.assertEqual(study.distinct(altered), 2)

    def test_snapshot_identity(self):
        with (
            TemporaryDirectory() as d,
            patch.object(study, "verified", return_value="test"),
        ):
            root = Path(d)
            study.register(root, root)
            with self.assertRaises(FileExistsError):
                study.register(root, root)
            with self.assertRaises(ValueError):
                study.run(root, root, "wide")
            with (
                patch.object(study, "verified", return_value="changed"),
                self.assertRaises(ValueError),
            ):
                study.run(root, root, "bybit")

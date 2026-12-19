"""Join the two long price windows with the last two weeks, without losing inherited positions."""

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_research_options_data import market

import research_joint_data as study
from research_experts_data import DAY, WARM


class JoinChecks(unittest.TestCase):
    def setUp(self):
        self.m = market(weeks=258, n=12, first=study.EARLY)
        self.a = replace(self.m, x=self.m.x[: WARM + 104 * 7])
        self.b = replace(self.m, x=self.m.x[104 * 7 : -14], first=study.START)
        self.new = self.m.x[-14:]

    def test_overlap_alignment_and_no_splicing(self):
        x = study.join(self.a, self.b, self.b.names, self.new)
        self.assertEqual(x.days, 258 * 7)
        np.testing.assert_array_equal(x.x, self.m.x)
        window = study.test_window(x)
        np.testing.assert_array_equal(window.x, self.m.x[156 * 7 :])
        self.assertEqual(window.days, 102 * 7)
        self.assertEqual(window.first, study.TEST)
        self.assertEqual(study.EXTEND + 14 * DAY, window.first + window.days * DAY)
        self.assertFalse(window.x.flags.writeable)
        with self.assertRaises(ValueError):
            study.join(self.a, self.b, self.b.names, self.new[1:])
        with self.assertRaises(ValueError):
            study.join(self.a, self.b, tuple(reversed(self.b.names)), self.new)
        with self.assertRaises(ValueError):
            study.join(
                self.a,
                replace(self.b, first=study.START + 7 * DAY),
                self.b.names,
                self.new,
            )
        with self.assertRaises(ValueError):
            study.test_window(self.a)

    def test_nonmatching_warmup_and_wrong_source(self):
        x = self.b.x.copy()
        x[0, 0, 6] += 50
        with self.assertRaises(ValueError):
            study.join(self.a, replace(self.b, x=x), self.b.names, self.new)
        with self.assertRaises(ValueError):
            study.join(replace(self.a, venue="kucoin"), self.b, self.b.names, self.new)

    def test_not_enough_cohort_members(self):
        with (
            patch.object(study, "extension", return_value=(self.b.names, self.new)),
            patch.object(study, "load") as reader,
        ):
            reader.side_effect = lambda root, tag: (
                self.a if tag == "earlier" else self.b
            )
            with self.assertRaises(ValueError):
                study.market(Path("."))

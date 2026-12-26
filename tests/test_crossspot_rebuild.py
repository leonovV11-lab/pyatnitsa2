"""Audit the independent historical checker, including pre-start exits."""

from array import array
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import research_crossspot_rebuild as rebuild
from research_crossspot_signals import EPOCH
from research_crossspot_verify import previous_cohort


def series():
    bars = np.tile(
        [100.0, 100.0, 100.0, 100.0, 25.0, 2500.0, 10.0, 16.0, 1600.0], (90, 1)
    )
    bars[15, :4] = 99.0
    bars[16:, :4] = 99.1
    return bars


class Recovery(TestCase):
    def test_pre_start_candidate_settles_after_boundary(self):
        names = tuple(map(str, range(31)))

        def load(k):
            x = series()
            if k != "0":
                x[:, :4] = 100.0
            return x

        inputs = {
            k: {
                "grid_sha256": sha256(load(k)).hexdigest(),
                "observed": 69,
                "comparable": 69,
                "ideas": 0,
            }
            for k in names
        }
        exports = {k: array("d") for k in names}
        minutes = np.tile([31, 31, 0], (69, 1))
        minutes[31 - 20, 2] = 1
        with patch.multiple(rebuild, FIRST=20, LAST=90, START=EPOCH + 21 * 60):
            hist, verification = rebuild.rebuild(names, load, inputs, exports, minutes)
            self.assertEqual(verification["matched_paths"], 0)
            self.assertEqual(verification["matured_after_start"], 1)
            self.assertEqual(sum(v[0] for v in hist.values()), 1)
            self.assertEqual(verification["boundary_by_group"][0], 1)
            minutes[0, 1] = 30
            with self.assertRaisesRegex(ValueError, "minute panel"):
                rebuild.rebuild(names, load, inputs, exports, minutes)

    def test_panel_tamper_detection(self):
        names = tuple(map(str, range(31)))

        def load(k):
            x = series()
            if k != "0":
                x[:, :4] = 100.0
            return x

        with patch.multiple(rebuild, FIRST=16, LAST=90, START=EPOCH + 17 * 60):
            inputs = {
                k: {
                    "grid_sha256": sha256(load(k)).hexdigest(),
                    "observed": 73,
                    "comparable": 73,
                    "ideas": int(k == "0"),
                }
                for k in names
            }
            exports = {k: array("d") for k in names}
            minutes = np.tile([31, 31, 0], (73, 1))
            minutes[31 - 16, 2] = 1
            census = rebuild.snapshot(names, load, inputs, 90)
            rows = list(rebuild.independently_score(load("0"), census, 90))
            self.assertEqual(len(rows), 1)
            exports["0"].extend(rows[0])
            rebuild.rebuild(names, load, inputs, exports, minutes)
            exports["0"][-1] += 0.1
            with self.assertRaisesRegex(ValueError, "minute or price"):
                rebuild.rebuild(names, load, inputs, exports, minutes)

    def test_stale_gap_timeout_and_unfilled(self):
        bars = series()
        self.assertEqual(rebuild.reconstruct(bars, 16, 90)[0], "time")
        bars[48:52, 4:7] = 0
        self.assertEqual(rebuild.reconstruct(bars, 16, 90)[2], EPOCH + 52 * 60)
        bars[40] = np.nan
        self.assertEqual(rebuild.reconstruct(bars, 16, 90)[0], "writeoff")
        bars[18, 0] = 106
        self.assertEqual(rebuild.reconstruct(bars, 16, 90)[0], "outside")
        bars[18, 6] = 0
        self.assertEqual(rebuild.reconstruct(bars, 16, 90)[0], "inactive")
        self.assertEqual(rebuild.reconstruct(bars, 16, 48)[0], "boundary")
        self.assertEqual(rebuild.reconstruct(bars, 16, 49)[0], "boundary")

    def test_equal_days_for_quantiles_too(self):
        groups = {
            (0, 0): [1, -0.02, 0, 0, [-0.02]],
            (1, 0): [3, 0.06, 3, 3, [0.01, 0.02, 0.03]],
            (2, 0): [1, 0.9, 1, 1, [0.9]],
        }
        r = previous_cohort(groups, 2, 0)
        self.assertEqual([r["q10"], r["q50"], r["q90"]], [-0.02, -0.02, 0.03])

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_launch_adaptive_study import NAMES, G, tape

from research_launch_adaptive_study import export, run
from research_launch_adaptive_verify import solve, validate, verify, weighted
from research_launch_okx_source import START


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = run(START, NAMES, (G,) * 3, tape())

    def test_counts_calibration_and_clock_are_binding(self):
        s = self.s
        r = validate(s.train, s.scores, s.model, s.start, s.stop)
        self.assertEqual(r["models"], 4)
        self.assertEqual(r["checked"], 144)
        self.assertLess(r["max_coefficient_error"], 1e-8)
        for field in ("coefficients", "window", "counts", "adjust", "residual"):
            clone = {k: v.copy() for k, v in s.model.items()}
            clone[field].flat[0] += 1
            self.assertRaises(
                ValueError, validate, s.train, s.scores, clone, s.start, s.stop
            )
        for field in (
            "old",
            "recent",
            "expected",
            "p_fill",
            "up",
            "rank",
            "refit",
            "low",
        ):
            clone = {k: v.copy() for k, v in s.scores.items()}
            clone[field].flat[0] += 1
            self.assertRaises(
                ValueError, validate, s.train, clone, s.model, s.start, s.stop
            )

    def test_precision_and_weights(self):
        t = np.array([0, 0, 0, 1])
        np.testing.assert_allclose(weighted(t), [1 / 6, 1 / 6, 1 / 6, 0.5])
        x = np.zeros((4, 2))
        y = np.array([1.0, 2.0, 3.0, 4.0])[:, None]
        np.testing.assert_allclose(solve(t, x, y)[:, 0], [3.0, 0.0, 0.0], atol=1e-9)

    def test_exports_and_detects_tamper(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "sample"
            export(p, self.s, {"market": {}}, "test")
            path = Path(td) / "day.csv"
            a = verify(p, "2026-12-15", path)
            self.assertEqual(a["exported"], 144)
            self.assertEqual(len(path.read_text().splitlines()), 145)
            with (p / "orders.csv").open("ab") as h:
                h.write(b"\n")
            self.assertRaises(ValueError, verify, p)

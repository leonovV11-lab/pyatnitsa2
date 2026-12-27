from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import research_launch_panel as p
import research_launch_verify as v
from research_launch_model import (
    ARMS,
    assessment,
    combine,
    inputs,
    labeled,
    transform,
    validation,
)
from research_launch_study import study


class Check(TestCase):
    def setUp(self):
        self.x = np.tile(
            [100.0, 100.2, 99.5, 100, 100, 10000, 100, 50, 5000], (p.LENGTH, 4, 1)
        )
        self.ids = np.arange(4)
        self.rows = p.build_week(self.x, self.ids, len(self.ids))
        self.names = ("AUSDT", "BUSDT", "CUSDT", "DUSDT")

    def test_detect_wrong_future(self):
        r = v.audit_week(1, self.rows, self.ids, self.x)
        self.assertEqual(r["paths"], len(self.rows["asset"]) * 2)
        self.rows["net"][0] += 0.001
        with self.assertRaises(AssertionError):
            v.audit_week(1, self.rows, self.ids, self.x)

    def test_detect_feature_mismatch(self):
        self.rows["features"][1, 2] = 0.03
        with self.assertRaises(AssertionError):
            v.audit_week(0, self.rows, self.ids, self.x)

    def test_rebuild_ranks(self):
        f = {
            "rank": np.tile([2, 3, 1, 4], 42),
            "approved": np.tile([True, False, True, False], 42),
        }
        q = v.rank(0, self.rows, f, "full")
        self.assertEqual(q[0], [2, 0])
        self.assertEqual(v.rank(0, self.rows, f, "ungated")[0], [2, 0, 1, 3])
        self.assertFalse(v.rank(0, self.rows, f, "after").get(0, []))

    def test_verify_ledger_detects_tampering(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for w in [-5, -4, -3, -2, 0]:
                p.save_week(root, w, self.names, self.ids, self.x, self.rows)
            heads = np.full((len(self.rows["tick"]), 4), 0.2)
            fit = transform(
                inputs(self.rows),
                heads,
                {
                    k: assessment(labeled(self.rows), combine(self.rows, heads))
                    for k in validation(0)
                },
                0,
            )
            fit["approved"][:] = True
            with (
                patch("research_launch_study.load_predictions", return_value=fit),
                patch("research_launch_verify.load_predictions", return_value=fit),
            ):
                study(root, root, root, 0, 1)
                self.assertGreaterEqual(len(v.verify_cash(root, root, root)), len(ARMS))
                curves = p.read_npz(root / "equity.npz")
                curves["full"][10] += 1.0
                p.safe_npz(root / "equity.npz", **curves)
                with self.assertRaises(AssertionError):
                    v.verify_cash(root, root, root)

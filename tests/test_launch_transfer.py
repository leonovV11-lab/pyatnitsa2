"""Archive assembly must not expose future prices or shift the Moscow clock."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_horizon_model import digest
from research_launch_panel import WEEK, safe_npz, weekfile
from research_launch_transfer import DAYS, history, interval, sample


class Tape:
    names = ("BTCUSDT", "ETHUSDT")

    def items(self, month, symbols=None):
        import calendar

        y, m = map(int, month.split("-"))
        count = calendar.monthrange(y, m)[1] * 288
        for name in self.names:
            yield name, np.arange(count), np.full((count, 9), float(m))


class Earlier(unittest.TestCase):
    def test_transfer_mark_tampering(self):
        from research_launch_transfer import verified_marks

        w = -43
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = root / "mark" / weekfile(w)
            q = np.ones((WEEK, 1))
            safe_npz(f, week=w, ids=[2], marks=q)
            data = {f.name: {"mark": digest(f)}}
            (root / "manifest.json").write_text(json.dumps(data), encoding="utf8")
            np.testing.assert_array_equal(verified_marks(root, w)["marks"], q)
            safe_npz(f, week=w, ids=[2], marks=q * 2)
            with self.assertRaisesRegex(ValueError, "changed transfer quotes"):
                verified_marks(root, w)

    def test_window_over_year(self):
        names, ids, data = interval(Tape(), -52)
        self.assertEqual(names, Tape.names)
        self.assertEqual(data.shape, (2 * WEEK, 2, 9))
        self.assertEqual(data[WEEK + 35, 1, 0], 12.0)
        self.assertEqual(data[WEEK + 36, 0, 0], 1.0)
        np.testing.assert_array_equal(ids, [0, 1])
        self.assertEqual(list(DAYS), list(range(-59, -31)))
        self.assertEqual(list(history(-43)), list(range(-59, -44)))
        self.assertEqual(list(history(-32)), list(range(-59, -33)))

    def test_changes_only_after_last_decision_leave_all_features_intact(self):
        names, ids, x = interval(Tape(), -43)
        x[:, :, :4] = 10.0
        x[:, :, 4] = 1000.0
        x[:, :, 5] = 10000.0
        x[:, :, 6] = 70
        x[:, :, 7] = 500.0
        x[:, :, 8] = 5000.0
        a, d, z = sample(-43, names, ids, x)
        changed = x.copy()
        changed[WEEK + 1200 :, :, :4] = 1.0
        changed[WEEK + 1200 :, :, 5] = 1000.0
        b, e, other = sample(-43, names, ids, changed)
        self.assertEqual(len(a["tick"]), 10)
        for k in (
            "tick",
            "asset",
            "features",
            "reference",
            "turnover",
            "momentum",
            "background",
        ):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(z["spot"], other["spot"])
        self.assertTrue((d["net"] != e["net"]).all())

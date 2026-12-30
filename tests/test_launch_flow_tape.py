"""Archive trust boundary and causal taker-flow features."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_flow_tape import FLOW, augment, exposure, load_one, sync, validate


def rows(n=90):
    x = np.tile(np.array([4, 5, 3, 4, 100, 400, 300, 100, 10, 8], float), (n, 1))
    return x


class TapeTest(unittest.TestCase):
    def test_side_and_calendar_must_reconcile(self):
        z = rows()
        valid = np.ones(90, bool)
        t = np.arange(90, dtype=np.int64)
        validate(t, z, valid)
        self.assertRaises(
            ValueError, validate, t + np.r_[0, 0, np.ones(88, dtype=np.int64)], z, valid
        )
        for col, value in [
            (0, 0),
            (1, 3),
            (4, 44),
            (5, 0),
            (6, 100),
            (7, -0.1),
            (8, 9.2),
            (9, 11),
            (9, 0),
        ]:
            x = z.copy()
            x[4, col] = value
            self.assertRaises(ValueError, validate, t, x, valid)
        valid[0] = False
        self.assertRaises(ValueError, validate, t, z, valid)
        z[0] = np.nan
        validate(t, z, valid)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.npz"
            path.write_bytes(b"invalid")
            self.assertRaises(ValueError, load_one, path, "0" * 64)

    def test_price_or_quantity_discrepancy_removes_bar(self):
        z = rows()
        a = z[:, :6].copy()
        a[3, 0] = np.nan
        a[2, 1] += 0.01
        a[7, 5] += np.spacing(400.0)
        s, details = sync(z, a)
        self.assertEqual(details["changed"], 1)
        self.assertEqual(details["unavailable"], 1)
        self.assertEqual(details["rounding"], 1)
        self.assertEqual(details["same"], 87)
        self.assertTrue(np.isnan(s[[2, 3]]).all())
        np.testing.assert_equal(s[7], z[7, 5:])

    def test_one_closed_bar_of_delay_and_rolling_window(self):
        z = np.stack((rows(96)[:, 5:], rows(96)[:, 5:]), axis=1)
        a = exposure(z, 78)
        np.testing.assert_allclose(a, [0.5, 0.5, 0.6, 0.5, 0.5, 0.6])
        z[77:] = np.nan
        np.testing.assert_equal(exposure(z, 78), a)
        z[76, 0, 1:3] = [0.0, 400.0]
        b = exposure(z, 78)
        self.assertAlmostEqual(b[0], 0.25)
        self.assertAlmostEqual(b[1], 0.5 - 1.5 / 72)
        z[5, 1] = np.nan
        self.assertTrue(np.isnan(exposure(z, 78)).all())
        self.assertRaises(ValueError, exposure, z, 72)
        self.assertRaises(ValueError, exposure, z, 102)

    def test_feature_interactions_and_missing_tape(self):
        x = np.ones((2, 13))
        x[1, 0] = 3
        x[1, 4] = -100
        f = augment(x, np.full(6, 0.5))
        self.assertEqual(f.shape, (2, 13 + len(FLOW)))
        np.testing.assert_equal(f[1, -2:], [1, -1])
        np.testing.assert_equal(f[:, :13], x)
        self.assertRaises(ValueError, augment, x, np.full(6, np.nan))
        self.assertRaises(ValueError, augment, x, np.full(6, 1.01))

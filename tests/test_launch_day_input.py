"""Compressed replay inputs keep outcomes separate from eligible rows."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_day_features import context
from research_launch_day_input import add, post, pre, read_panel, write_panel
from research_launch_day_trade import BASE, HEAVY, execution, marks, settle


class Snapshot(unittest.TestCase):
    def test_columns_roundtrip_preserves_outcomes(self):
        tick = 252
        names = ("BTCUSDT", "ETHUSDT", "JUPUSDT")
        data = np.ones((288, 3, 9), float)
        data[:, :, 4:6] = 40000
        data[:, :, 6] = 90
        data[:, :, 7:] = 20000
        a = data[:36].copy()
        a[4, 0, :] = np.nan
        a[1, 1, 0] = 1.1
        a[4, 2, 3] = 0.94
        p = context(tick, names, data)
        packed = add(p, a)
        p2 = context(tick + 36, names, data * 0.00001)
        z = add(p2, a)
        self.assertEqual(len(p2.ids), 0)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.npz"
            sha = write_panel(path, [packed, z], names)
            x = read_panel(path, sha)
            self.assertEqual(x["meta"].shape[0], 2)
            self.assertRaises(ValueError, read_panel, path, "0" * 64)
            p1 = pre(x, 0)
            self.assertEqual(p1.meta, p.meta)
            np.testing.assert_allclose(p1.features, p.features, rtol=1.0e-6)
            self.assertEqual(p1.names, p.names)
            for costs in (BASE, HEAVY):
                u = execution(a, p.prices, costs)
                y, g = post(x, 0, p1, costs)
                for k in vars(u):
                    if k != "costs":
                        np.testing.assert_array_equal(getattr(y, k), getattr(u, k))
                np.testing.assert_allclose(
                    marks(y, settle(y, p1.offers(1000)), g),
                    marks(u, settle(u, p.offers(1000)), a),
                )
                self.assertEqual(len(post(x, 1, pre(x, 1), costs)[0].status), 0)
            self.assertRaises(ValueError, post, x, 1, p1, BASE)
            x["meta"][1, 0] += 1
            self.assertRaises(ValueError, pre, x, 1)

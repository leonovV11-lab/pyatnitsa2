import tempfile
import unittest
from pathlib import Path

import numpy as np

from research_crossspot_signals import EPOCH
from research_crossspot_study import build, quality, write_table


def data(n=121):
    return np.tile(
        [100.0, 100.0, 100.0, 100.0, 30.0, 3000.0, 12.0, 18.0, 1800.0], (n, 1)
    )


class CrossStudyTests(unittest.TestCase):
    def test_common_census_on_every_minute_and_all_symbols(self):
        assets = {f"C{i:03}USDT": data() for i in range(52)}
        assets["C000USDT"][1:16, :4] = 99.0
        assets["C001USDT"][1:16, :4] = 99.0
        assets["C051USDT"][:21] = np.nan
        names = tuple(assets)
        panel, rows, counts = build(
            names, assets.__getitem__, 121, EPOCH + 121 * 60, workers=2
        )
        self.assertEqual(panel.assets, 52)
        self.assertEqual((panel.listed[0], panel.listed[-1]), (51, 52))
        self.assertEqual(
            (panel.ready[0], panel.ready[16], panel.ready[-1]), (0, 51, 52)
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(counts), 52)
        self.assertAlmostEqual(rows[0][0].peers, -0.01 / 50)
        self.assertEqual(rows[1][0].stamp, rows[0][0].stamp)
        panel2, rows2, _ = build(
            names[::-1], assets.__getitem__, 121, EPOCH + 121 * 60, workers=1
        )
        np.testing.assert_array_equal(panel.ready, panel2.ready)
        self.assertEqual(rows, rows2)
        self.assertEqual(quality([])["scored"], 0)

    def test_duplicate_census_members_rejected(self):
        with self.assertRaises(ValueError):
            build(("XUSDT", "XUSDT"), lambda s: data(), 121, EPOCH + 121 * 60)

    def test_same_values_have_same_compressed_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.csv.gz", Path(d) / "b.csv.gz"
            for file in (a, b):
                write_table(file, [{"pair": "AUSDT", "value": 2}], ["pair", "value"])
            self.assertEqual(a.read_bytes(), b.read_bytes())

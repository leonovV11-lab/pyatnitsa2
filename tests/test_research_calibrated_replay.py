import unittest

import numpy as np

from research_calibrated_data import ALL, Extended
from research_calibrated_forecast import STUDIES, Study
from research_calibrated_replay import allocate, run, valid_block
from research_forecast_data import FIRST, WARM, WEEK, Panel


def panels() -> dict[str, Panel]:
    names = (
        "AAA",
        "BBB",
        "BTC",
        "CCC",
        "DDD",
        "EEE",
        "ETH",
        "FFF",
        "GGG",
        "HHH",
        "III",
        "JJJ",
    )
    x = np.full((WARM + 14, len(names), 9), np.nan)
    x[:, :, :8] = [10.0, 10.0, 10.0, 11.0, 9.0, 10.0, 2e6, 10.0]
    x[WARM + 6, :, 0] = 11.0
    return {v: Extended(v, FIRST, names, x) for v in ALL}


class ReplayTest(unittest.TestCase):
    def test_five_wallets_share_1000_and_never_exceed_eight_slots(self):
        p = panels()
        a = [
            (v, s)
            for v, pair in zip(ALL, ("AB", "CD", "EF", "GH", "IJ"), strict=True)
            for s in (x * 3 for x in pair)
        ]
        with self.assertRaises(ValueError):
            allocate(p, [a, []], 2)
        with self.assertRaises(ValueError):
            allocate(p, [[(ALL[0], "AAA"), (ALL[1], "AAA")], []], 2)
        with self.assertRaises(ValueError):
            allocate(p, [[a[0], a[0]], []], 2)
        with self.assertRaises(ValueError):
            allocate(p, [a[:2]], 2)
        with self.assertRaises(ValueError):
            allocate(p, [[(ALL[0], "AAA"), (ALL[0], "BBB"), (ALL[0], "CCC")], []], 2)
        scope = Study(FIRST, 2, ALL, ("original",))
        b = run(p, scope, [a[:8], []], "base")
        self.assertLessEqual(b["weeks"][0]["debit"], 800.0)
        self.assertAlmostEqual(b["summary"]["initial"], 1000.0)
        self.assertEqual(b["summary"]["trades"], 8)
        self.assertEqual(b["summary"]["idle"], 1)
        self.assertEqual(b["summary"]["hits"], 1)
        self.assertEqual(b["weeks"][1]["net"], 0)
        self.assertAlmostEqual(sum(b["venues"].values()), b["summary"]["end"])

    def test_writeoff_stays_in_portfolio(self):
        p = panels()
        a = p["okx"]
        x = a.x.copy()
        x[WARM + 6, 0, 0] = np.nan
        p["okx"] = Extended("okx", FIRST, a.names, x)
        b = run(p, Study(FIRST, 2, ALL, ("original",)), [[("okx", "AAA")], []], "base")
        self.assertLess(b["summary"]["net"], -90)
        self.assertEqual(b["summary"]["lost"], 1)
        self.assertEqual(b["summary"]["hits"], 0)

    def test_registry_is_frozen_and_requires_lag(self):
        self.assertEqual(STUDIES["original"].weeks, 102)
        self.assertEqual(STUDIES["all"].weeks, 103)
        self.assertEqual(STUDIES["last"].start, FIRST + 102 * WEEK)
        with self.assertRaises(ValueError):
            valid_block({"stamp": FIRST, "rows": [], "orders": {}}, FIRST, panels())

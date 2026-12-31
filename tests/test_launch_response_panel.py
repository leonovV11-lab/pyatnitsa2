"""The score matrix never receives an observation from the execution period."""

import unittest

import numpy as np

from research_launch_response_panel import (
    FEATURES,
    calendar,
    inputs,
    pack,
    placement,
    validate_packet,
)
from research_launch_universe_features import (
    AFTER,
    DAY,
    HOUR,
    LOOKBACK,
    START,
    STOP,
    Tile,
)

N = ("AAA-USDT", "BTC-USDT", "ZZZ-USDT")


def synthetic():
    a = np.tile(
        [100.0, 102.0, 98.0, 100.0, 1000.0, 100000.0], (LOOKBACK + HOUR + AFTER, 3, 1)
    )
    a[LOOKBACK - 1, 0, :4] = [100.0, 104.0, 99.0, 103.0]
    return a


class Panel(unittest.TestCase):
    def test_holdout_rejects_two_aggregation_rules_before_first_bar(self):
        from pathlib import Path

        from research_launch_response_panel import holdout

        legacy = (Path("unused"), {})
        updated = (Path("unused"), {"aggregation": "active-minutes-v1"})
        with self.assertRaisesRegex(ValueError, "aggregation"):
            next(holdout(legacy, updated, ("AAA-USDT",)))

    def test_enriched_features_and_illiquid_rows(self):
        a = synthetic()
        a[0, 2, :] = np.nan
        tile = Tile(START, START + HOUR, N, a)
        x = inputs(tile, START)
        self.assertEqual(x["asset"].tolist(), [0, 1])
        self.assertEqual(x["X"].shape, (2, len(FEATURES)))
        self.assertEqual(x["X"].dtype, np.float32)
        self.assertAlmostEqual(x["X"][0, FEATURES.index("r5")], 0.03, places=6)
        self.assertTrue(np.isfinite(x["X"]).all())
        self.assertEqual(set(x), {"asset", "tick", "price", "hour", "X"})

    def test_same_prices_before_decision_different_labels_after_decision(self):
        a = synthetic()
        b = a.copy()
        b[LOOKBACK + 1 :, 1, :] = [120.0, 120.0, 120.0, 120.0, 1000.0, 120000.0]
        left = pack(Tile(START, START + HOUR, N, a), "train")
        right = pack(Tile(START, START + HOUR, N, b), "train")
        for key in ("tick", "asset", "hour", "price", "X"):
            np.testing.assert_array_equal(left[key], right[key])
        self.assertEqual((left["reason"][1], right["reason"][1]), ("time", "limit"))
        self.assertNotEqual(left["net"][1], right["net"][1])

    def test_boundaries_of_three_training_blocks(self):
        edges = calendar("train")
        self.assertEqual(list(np.diff(edges) // DAY), [121, 122, 122])
        self.assertEqual(calendar("test"), (STOP, STOP + 182 * DAY))
        for end in edges[1:]:
            t = end - 6 * HOUR
            z = pack(Tile(t, t + HOUR, N, synthetic()), "train")
            self.assertTrue(np.all(z["fill"] == -1))
            self.assertTrue(np.isnan(z["net"]).all())
            t = end - 7 * HOUR
            z = pack(Tile(t, t + HOUR, N, synthetic()), "train")
            self.assertTrue(np.all(z["fill"] >= 0))
        self.assertRaises(ValueError, calendar, "pilot")
        self.assertRaises(
            ValueError, pack, Tile(STOP, STOP + HOUR, N, synthetic()), "train"
        )

    def test_empty_market_and_invalid_size(self):
        a = synthetic()
        a[:] = np.nan
        x = pack(Tile(START, START + HOUR, N, a), "train")
        self.assertEqual(x["X"].shape, (0, len(FEATURES)))
        z = pack(Tile(START, START + HOUR, N, synthetic()), "train")
        validate_packet(z, START, START + HOUR, 3)
        z["X"][0, 0] = np.inf
        self.assertRaises(ValueError, validate_packet, z, START, START + HOUR, 3)

    def test_exact_archive_mapping_across_train_test(self):
        self.assertEqual(placement(STOP), ("year", "2026-07-01", 60))
        self.assertEqual(placement(STOP + DAY - 61), ("year", "2026-07-01", 287))
        self.assertEqual(placement(STOP + DAY - 60), ("next", "2026-07-02", 0))
        self.assertEqual(placement(STOP + 182 * DAY - 1), ("next", "2026-12-30", 59))
        self.assertRaises(ValueError, placement, STOP + 182 * DAY)

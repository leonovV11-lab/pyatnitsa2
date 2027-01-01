"""The partial cache cannot become an evaluation source without a full seal."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_day_study import file_hash
from research_launch_panel import safe_npz
from research_launch_universe_data import (
    active_names,
    commit,
    day,
    label,
    read_seal,
    symbol_class,
    symbols,
    valid,
)


class DailyData(unittest.TestCase):
    def test_spring_and_video_without_implicit_fills(self):
        from research_launch_universe_data import CATALOGUES, calendar

        tags = calendar("spring")
        self.assertEqual(
            (len(tags), tags[0], tags[-1]), (83, "2024-04-30", "2024-07-21")
        )
        self.assertEqual(calendar("video"), ("2026-12-31",))
        self.assertEqual(
            CATALOGUES["spring"],
            "e8e69cc6d21d5222321c282761e4f3ec9a452bb5773b1895232cec701d025a81",
        )
        self.assertEqual(
            CATALOGUES["video"],
            "9b06241324036421b4ac8a55a71117462331f02276fe0e909852ba4f4960e526",
        )
        for k in ("extra", "past", "year", "next"):
            self.assertTrue(set(tags).isdisjoint(calendar(k)))
            with self.assertRaises(ValueError):
                label("2026-12-31", k)
        self.assertRaises(ValueError, label, "2027-01-01", "video")
        self.assertRaises(ValueError, label, "2024-07-22", "spring")

    def test_extra_archive_ends_before_past_and_is_independently_sealed(self):
        from research_launch_universe_data import CATALOGUES, calendar

        extra = calendar("extra")
        self.assertEqual(
            (len(extra), extra[0], extra[-1]), (53, "2024-09-09", "2024-10-31")
        )
        for p in ("past", "year", "next"):
            self.assertTrue(set(extra).isdisjoint(calendar(p)))
            with self.assertRaises(ValueError):
                label(extra[0], p)
        self.assertEqual(
            CATALOGUES["extra"],
            "297f52483a54fca18028fc7e8ca64620bba071377533548b1d49449520972d4b",
        )
        self.assertEqual(label(extra[-1], "extra"), "2024-10-31.npz")
        self.assertRaises(ValueError, label, "2024-11-01", "extra")

    def test_past_series_separate_from_warmup_and_its_own_seal(self):
        from research_launch_universe_data import CATALOGUES, calendar

        days = calendar("past")
        self.assertEqual(
            (len(days), days[0], days[-1]), (212, "2024-11-01", "2025-05-31")
        )
        self.assertTrue(set(days).isdisjoint(calendar("year")))
        self.assertTrue(set(days).isdisjoint(calendar("next")))
        self.assertEqual(
            CATALOGUES["past"],
            "2c9fa0b3ad619cefc440b76247a4d6a8d6fa1d9fbb0f44c401f77a415e44edf1",
        )
        self.assertEqual(label(days[0], "past"), days[0] + ".npz")
        self.assertRaises(ValueError, label, days[-1])
        self.assertRaises(ValueError, label, "2025-06-01", "past")

    def test_aggregation_must_match_across_receipts_and_holdout(self):
        from research_launch_universe_data import same_aggregation

        current = {"aggregation": "active-minutes-v1"}
        same_aggregation({}, {})
        same_aggregation(current, current)
        self.assertRaises(ValueError, same_aggregation, {}, current)
        self.assertRaises(ValueError, same_aggregation, current, {})
        self.assertRaises(
            ValueError,
            same_aggregation,
            {"aggregation": "weird"},
            {"aggregation": "weird"},
        )
        self.assertRaises(ValueError, same_aggregation, {}, {"aggregation": None})

    def test_new_receipt_stamps_price_method(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            tag = "2025-06-01"
            bars = np.full((288, 1, 6), np.nan)
            meta = {"sha256": "f" * 64, "member_sha256": "a" * 64}
            rec = commit(p, tag, ("ABC-USDT",), bars, {"names": 1}, meta)
            self.assertEqual(rec["aggregation"], "active-minutes-v1")
            self.assertRaises(
                (ValueError, OSError),
                commit,
                p,
                tag,
                ("ABC-USDT",),
                bars,
                {"names": 1},
                meta,
                traded=False,
            )

    def test_sorted_labels_and_filter_are_distinct(self):
        self.assertEqual(label("2025-08-02"), "2025-08-02.npz")
        self.assertRaises(ValueError, label, "../x")
        self.assertRaises(ValueError, label, "2025-05-31")
        self.assertEqual(symbol_class("BTC-USDT"), "crypto")
        self.assertEqual(symbol_class("OLDCOIN-USDT"), "crypto")
        self.assertNotEqual(symbol_class("XAUT-USDT"), "crypto")
        self.assertNotEqual(symbol_class("USDC-USDT"), "crypto")
        self.assertNotEqual(symbol_class("XTESTA-USDT"), "crypto")
        self.assertNotEqual(symbol_class("XAAPL-USDT"), "crypto")
        self.assertNotEqual(symbol_class("BTC3L-USDT"), "crypto")
        self.assertEqual(
            active_names(("A-USDT", "OLDCOIN-USDT", "USDC-USDT")),
            ("A-USDT", "OLDCOIN-USDT"),
        )
        self.assertRaises(ValueError, symbols, ["ETH-USDT", "BTC-USDT"])
        self.assertRaises(ValueError, symbols, ["A-USDT", "A-USDT"])

    def test_new_calendar_keeps_disjoint_artifacts_on_boundary(self):
        self.assertEqual(label("2026-07-01"), "2026-07-01.npz")
        self.assertRaises(ValueError, label, "2026-07-02")
        self.assertRaises(ValueError, label, "2026-07-01", "next")
        self.assertEqual(label("2026-07-02", "next"), "2026-07-02.npz")
        self.assertEqual(label("2026-12-30", "next"), "2026-12-30.npz")
        self.assertRaises(ValueError, label, "2026-12-31", "next")
        self.assertRaises(ValueError, label, "2026-07-29", "other")
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            tag = "2026-09-11"
            bars = np.full((288, 1, 6), np.nan)
            names = ("ABC-USDT",)
            meta = {"sha256": "f" * 64, "member_sha256": "a" * 64}
            rec = commit(p, tag, names, bars, {"names": 1}, meta, "next")
            self.assertEqual(day(p, tag, rec["data_sha256"], "next")[0], names)
            self.assertRaises(ValueError, day, p, tag, rec["data_sha256"])
            self.assertRaises((ValueError, OSError), read_seal, p, "0" * 64, "next")

    def test_missing_must_cover_whole_bar(self):
        a = np.full((288, 1, 6), np.nan)
        names = ("ABC-USDT",)
        valid(names, a)
        a[0, 0] = [1.0, 1.0, 1.0, 1.0, 1.0, np.nan]
        self.assertRaises(ValueError, valid, names, a)
        a[0, 0] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        valid(names, a)
        self.assertRaises(ValueError, valid, names, a[:-1])

    def test_cache_has_no_path_to_training_until_complete(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            tag = "2025-06-01"
            bars = np.full((288, 1, 6), np.nan)
            names = ("ABC-USDT",)
            meta = {"sha256": "f" * 64, "member_sha256": "a" * 64}
            rec = commit(p, tag, names, bars, {"names": 1}, meta)
            data = p / label(tag)
            self.assertEqual(rec["data_sha256"], file_hash(data))
            self.assertEqual(day(p, tag, rec["data_sha256"])[0], names)
            self.assertRaises((ValueError, OSError), read_seal, p, "0" * 64)
            self.assertRaises(ValueError, day, p, tag, "1" * 64)
            safe_npz(data, names=np.array(names), bars=bars[:2])
            self.assertRaises(ValueError, day, p, tag, file_hash(data))
            self.assertRaises(
                ValueError, commit, p, tag, names, bars, {"names": 1}, meta
            )

"""Point-in-time news checks using synthetic, deliberately shifted releases."""

import csv
import gzip
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from research_launch_news import build, gdelt

T = int(datetime(2025, 10, 15, 13, tzinfo=UTC).timestamp())
DAY = 86400


def iso(t):
    return datetime.fromtimestamp(t, UTC).isoformat()


def write(path, fields, rows):
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "wt", newline="", encoding="utf-8"
    ) as stream:
        out = csv.writer(stream)
        out.writerow(fields.split())
        out.writerows(rows)


class NewsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.news, self.macro = self.root / "news_explore", self.root / "macro_explore"
        self.news.mkdir()
        self.macro.mkdir()
        self.times = np.array([T - 14400, T, T + 14400, T + DAY, T + DAY + 14400])
        self.names = ("BTCUSDT", "ETHUSDT", "1000XUSDT")
        write(
            self.news / "events_4h.csv.gz",
            "decision_utc bybit_4h bybit_24h okx_4h okx_24h fng fomc_24h",
            [(iso(t), 1, 4, 0, 1, 10 + j, 0) for j, t in enumerate(self.times)],
        )
        self.exchange("bybit", [])
        self.exchange("okx", [])
        self.releases([])
        self.announced([])

    def exchange(self, name, items):
        write(
            self.news / (name + "_events.csv.gz"),
            "published_utc model_after_utc category usdt_base_hint ticker_hint",
            [(iso(t - 900), iso(t), k, hints, "BTC ETH") for t, k, hints in items],
        )

    def releases(self, items):
        write(
            self.macro / "releases.csv",
            "event release_utc release_ms visible_after_ms",
            [
                (kind, iso(t - 300), (t - 300) * 1000, t * 1000)
                for kind, t, _, _ in items
            ],
        )
        write(
            self.macro / "archived_headlines.csv",
            "event release_utc metric archived_value",
            [
                (kind, iso(t - 300), field, value)
                for kind, t, field, value in reversed(items)
            ],
        )

    def announced(self, items):
        write(
            self.macro / "announced.csv",
            "event known_after_ms scheduled_ms",
            [(kind, known * 1000, when * 1000) for kind, known, when in items],
        )

    def test_scheduled_and_actual_are_distinct_and_do_not_revise_each_other(self):
        self.announced([("CPI", T - DAY * 3, T), ("NFP", T, T + DAY)])
        self.releases(
            [
                ("CPI", T + 14400, "cpi_sa_pct_2m", 0.2),
                ("NFP", T - 14400, "nfp_change_jobs", 42000),
                ("FOMC", T, "target_change_bp", 0),
            ]
        )
        g, _ = build(self.root, self.times, self.names)
        np.testing.assert_array_equal(g["cpi_announced_24h"], [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(g["nfp_announced_24h"], [0, 1, 1, 0, 0])
        np.testing.assert_array_equal(g["cpi_released_24h"], [0, 0, 1, 1, 0])
        np.testing.assert_array_equal(
            g["cpi_sa_pct_2m"], [np.nan, np.nan, 0.2, 0.2, np.nan]
        )
        self.assertTrue(np.isnan(g["cpi_sa_pct_1m"]).all())
        np.testing.assert_array_equal(
            g["nfp_change_jobs"], [42000, 42000, 42000, np.nan, np.nan]
        )
        np.testing.assert_array_equal(
            g["target_change_bp"], [np.nan, 0, 0, np.nan, np.nan]
        )
        self.assertTrue((g["fomc_24h"] == 0).all())
        self.assertTrue(all(v.dtype == np.float64 for v in g.values()))

    def test_exact_pair_only_and_computed_cutoffs(self):
        self.exchange(
            "bybit",
            [
                (T - 14400, "new_crypto", "BTC BTC ETH"),
                (T, "delistings", "ETH"),
                (T + 5, "maintenance_updates", "ETHUSDT X"),
            ],
        )
        self.exchange(
            "okx",
            [
                (T - 1, "announcements-new-listings", "1000X"),
                (T + 0.001, "announcements-delistings", "BTC"),
            ],
        )
        g, s = build(self.root, self.times, self.names)
        np.testing.assert_array_equal(g["fng"], [10, 11, 12, 13, 14])
        np.testing.assert_array_equal(
            s["mentions_4h"][:3], [[0, 0, 0], [1, 1, 1], [1, 1, 0]]
        )
        np.testing.assert_array_equal(s["mentions_24h"][3], [1, 1, 0])
        np.testing.assert_array_equal(s["listings_24h"][1], [1, 1, 1])
        np.testing.assert_array_equal(s["delistings_24h"][2], [1, 1, 0])
        np.testing.assert_array_equal(s["mentions_24h"][-1], [0, 0, 0])
        self.assertTrue(
            all(v.dtype == np.float32 and v.shape == (5, 3) for v in s.values())
        )

    def test_past_unchanged_on_future_release_and_subsample(self):
        self.releases([("CPI", T, "cpi_sa_pct_1m", -0.1)])
        before = build(self.root, self.times[[0, 2]], self.names)
        self.releases(
            [("CPI", T, "cpi_sa_pct_1m", -0.1), ("CPI", T + DAY, "cpi_sa_pct_1m", 2)]
        )
        self.exchange("okx", [(T + DAY, "announcements-delistings", "ETH")])
        self.announced([("NFP", T + DAY, T + DAY + 3600)])
        after = build(self.root, self.times, self.names)
        for expected, observed in zip(before, after, strict=True):
            self.assertEqual(list(expected), list(observed))
            for key, data in expected.items():
                np.testing.assert_array_equal(data, observed[key][[0, 2]], err_msg=key)

    def test_unknown_windows_and_grid_gaps_are_missing(self):
        write(
            self.news / "events_4h.csv.gz",
            "decision_utc bybit_4h bybit_24h okx_4h okx_24h fng",
            [(iso(T), 0, "", 0, 0, "")],
        )
        g, s = build(self.root, self.times, self.names)
        self.assertTrue(np.isnan(g["fng"]).all())
        self.assertTrue(np.isnan(s["mentions_24h"]).all())
        self.assertTrue(np.isnan(s["mentions_4h"][[0, 2, 3, 4]]).all())
        np.testing.assert_array_equal(s["mentions_4h"][1], 0)
        outside = np.array([1, 2000000000])
        g, _ = build(self.root, outside, ())
        self.assertTrue(np.isnan(g["cpi_released_24h"]).all())

    def test_optional_topics_never_fill_stale_days_or_enter_main_features(self):
        self.assertEqual(gdelt(self.root, self.times), {})
        write(
            self.news / "gdelt_crypto.csv",
            "date_utc model_after_utc count norm",
            [("2025-10-13", iso(T), 12, 100), ("2025-10-14", iso(T + DAY), 0, 0)],
        )
        out = gdelt(self.root, self.times)
        np.testing.assert_allclose(
            out["crypto_share"], [np.nan, 0.12, 0.12, np.nan, np.nan]
        )
        self.assertNotIn("crypto_share", build(self.root, self.times, self.names)[0])

    def test_optional_gpr_is_taken_only_at_matching_decisions(self):
        write(
            self.news / "gpr_4h.csv.gz",
            "decision_utc gpr_7 act_7 threat_7 age_h",
            [(iso(T), 125, 130, 123, 3), (iso(T + 14400), "", "", "", "")],
        )
        extra = gdelt(self.root, self.times)
        self.assertEqual(
            list(extra), ["gpr_7", "gpr_act_7", "gpr_threat_7", "gpr_age_h"]
        )
        np.testing.assert_array_equal(
            extra["gpr_7"], [np.nan, 125, np.nan, np.nan, np.nan]
        )
        self.assertEqual(extra["gpr_act_7"][1], 130)
        self.assertFalse(
            set(extra).intersection(build(self.root, self.times, self.names)[0])
        )

    def test_reject_early_availability_and_ambiguous_data(self):
        write(
            self.macro / "releases.csv",
            "event release_utc release_ms visible_after_ms",
            [("CPI", iso(T), T * 1000, T * 1000 + 1)],
        )
        with self.assertRaises(ValueError):
            build(self.root, self.times, self.names)
        self.releases([])
        write(
            self.news / "bybit_events.csv.gz",
            "published_utc model_after_utc category usdt_base_hint",
            [(iso(T), iso(T + 899), "new_crypto", "BTC")],
        )
        with self.assertRaises(ValueError):
            build(self.root, self.times, self.names)
        self.exchange("bybit", [])
        write(
            self.news / "events_4h.csv.gz", "decision_utc fng fng", [(iso(T), 10, 99)]
        )
        with self.assertRaises(ValueError):
            build(self.root, self.times, self.names)

    def test_no_lookahead_in_optional_topic_or_vintage_clock(self):
        write(
            self.news / "gpr_4h.csv.gz",
            "decision_utc gpr_7 act_7 threat_7 age_h",
            [(iso(T), 125, 130, 123, -1)],
        )
        with self.assertRaises(ValueError):
            gdelt(self.root, self.times)
        write(
            self.news / "gdelt_crypto.csv",
            "date_utc model_after_utc count norm",
            [("2025-10-15", iso(T), 10, 100)],
        )
        with self.assertRaises(ValueError):
            gdelt(self.root, self.times)

    def test_reject_nonchronological_or_inexact_inputs(self):
        for times in (
            self.times[::-1],
            np.array([T, T]),
            self.times[:, None],
            np.array([T + 0.5]),
        ):
            with self.assertRaises(ValueError):
                build(self.root, times, self.names)
        with self.assertRaises(ValueError):
            build(self.root, self.times, ("BTCUSDT", "BTCUSDT"))

    def test_ignore_ticker_only_events_and_expired_windows(self):
        self.exchange(
            "okx",
            [
                (T, "announcements-new-listings", ""),
                (T - 3 * DAY, "announcements-delistings", "BTC"),
                (T + 3 * DAY, "announcements-delistings", "ETH"),
            ],
        )
        _, individual = build(self.root, self.times, self.names)
        for counts in individual.values():
            np.testing.assert_array_equal(counts, 0)

    def test_reject_truncated_duplicate_or_unzoned_snapshots(self):
        path = self.news / "events_4h.csv.gz"
        for rows in (
            [(iso(T),)],
            [(iso(T), 50), (iso(T), 49)],
            [("2025-10-15T13:00:00", 50)],
        ):
            write(path, "decision_utc fng", rows)
            with self.assertRaises(ValueError):
                build(self.root, self.times, self.names)
        with gzip.open(path, "wb") as compressed:
            compressed.write(b"x" * 8_000_001)
        with self.assertRaises(ValueError):
            build(self.root, self.times, self.names)

    def test_duplicate_headlines_are_not_paired_by_row_position(self):
        event = ("NFP", T, "nfp_change_jobs", 10)
        self.releases([event, event])
        with self.assertRaisesRegex(ValueError, "duplicate release metric"):
            build(self.root, self.times, self.names)

    def test_extension_keeps_default_boundary_and_observes_extra_history(self):
        first = int(datetime(2026, 11, 28, tzinfo=UTC).timestamp())
        edge = first + 3 * DAY
        end = edge + 21 * DAY
        when = edge + 8 * DAY + 19 * 3600
        self.releases([("FOMC", when, "target_change_bp", 25)])
        self.announced([("FOMC", first - DAY, when)])
        ticks = np.array(
            [first, first + DAY + 300, edge - 1, edge, when - DAY, when, end - DAY, end]
        )
        base, _ = build(self.root, ticks, ())
        self.assertEqual(base["fomc_released_24h"][2], 0)
        self.assertTrue(np.isnan(base["fomc_released_24h"][3:]).all())
        self.assertTrue(np.isnan(base["target_change_bp"]).all())
        extra, _ = build(
            self.root, ticks, (), macro_start_ms=first * 1000, macro_stop_ms=end * 1000
        )
        np.testing.assert_array_equal(
            extra["fomc_released_24h"], [np.nan, 0, 0, 0, 0, 1, 0, np.nan]
        )
        np.testing.assert_array_equal(
            extra["fomc_announced_24h"], [0, 0, 0, 0, 1, 0, np.nan, np.nan]
        )
        self.assertEqual(extra["target_change_bp"][5], 25)
        again, _ = build(self.root, ticks, ())
        for key in base:
            np.testing.assert_array_equal(again[key], base[key])
        with self.assertRaises(ValueError):
            build(
                self.root,
                ticks,
                (),
                macro_start_ms=end * 1000,
                macro_stop_ms=first * 1000,
            )

"""Offline synthetic fixtures. No market data, credentials or network required."""

import hashlib
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import research_launch_tapes as tapes
from research_launch_paths import REASONS, paths


def tick(utc):
    return (
        int(
            (
                datetime.fromisoformat(utc + "+00:00")
                - datetime.fromisoformat("2024-12-30T00:00+03:00")
            ).total_seconds()
        )
        // 300
    )


def candle(at, price=10, idle=False):
    scale = 1000 if at.startswith("2024") else 1_000_000
    first = int(datetime.fromisoformat(at + "+00:00").timestamp()) * scale
    qty = 0 if idle else 2
    return (
        f"{first},{price},{price + 2},{price - 1},{price + 1},{qty},"
        f"{first + 300 * scale - 1},{qty * price},{qty},{qty // 2},{qty * price // 2},0\n"
    )


class TapesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.object(tapes.daily, "_fixed", return_value=("BTCUSDT", "ETHUSDT"))
        )
        self.enterContext(patch.dict(tapes._PINS, {}, clear=True))
        self.enterContext(
            patch("socket.socket.connect", side_effect=AssertionError("offline only"))
        )
        self.files = {}

    def archive(self, folder, period, rows, symbol="BTCUSDT"):
        dest = self.root / folder
        daily = len(period) == 10
        path = dest / period if daily else dest
        path.mkdir(parents=True, exist_ok=True)
        name = f"{symbol}-5m-{period}.zip"
        z = path / name
        with ZipFile(z, "w") as out:
            out.writestr(z.with_suffix(".csv").name, "".join(rows))
        digest = hashlib.sha256(z.read_bytes()).hexdigest()
        (path / (name + ".CHECKSUM")).write_bytes(f"{digest}  {name}\n".encode())
        pins = self.files.setdefault(folder, {})
        pins[name if daily else symbol] = digest
        data = json.dumps({"files": pins, "month": period[:7]}).encode()
        (dest / "download.json").write_bytes(data)
        tapes._PINS[folder] = hashlib.sha256(data).hexdigest()
        return z

    def test_training_hours_require_explicit_opt_in(self):
        self.archive("raw/2024-09", "2024-09", [candle("2024-09-08T20:00")])
        start = -16 * 2016 - 12
        request = ("BTCUSDT", start, 1)
        with self.assertRaises(ValueError):
            tapes.windows(self.root, [request])
        with self.assertRaises(ValueError):
            tapes.windows(self.root, [("BTCUSDT", start - 1, 1)], training=True)
        data = tapes.windows(self.root, [request], training=True)
        self.assertEqual(data[request][0, 0], 10.0)

    def test_zero_is_moscow_midnight_and_sparse_rows_keep_all_fields(self):
        self.archive(
            "raw/2024-12",
            "2024-12",
            [
                candle("2024-12-29T20:55", 9),
                candle("2024-12-29T21:00"),
                candle("2024-12-29T21:10", 12, True),
                candle("2024-12-29T21:15", 13),
            ],
        )
        request = ("BTCUSDT", 0, 3)
        missing = ("ETHUSDT", 0, 3)
        data = tapes.windows(self.root, [request, missing])
        self.assertEqual(data[request].shape, (3, 9))
        self.assertEqual(data[request].dtype, np.float64)
        np.testing.assert_array_equal(
            data[request][0], [10, 12, 9, 11, 2, 20, 2, 1, 10]
        )
        self.assertTrue(np.isnan(data[request][1]).all())
        np.testing.assert_array_equal(data[request][2], [12, 14, 11, 13, 0, 0, 0, 0, 0])
        self.assertTrue(np.isnan(data[missing]).all())

    def test_overlapping_year_boundary_read_once_no_shared_arrays(self):
        self.archive("raw/2024-12", "2024-12", [candle("2024-12-31T23:55")])
        self.archive("raw/2025-01", "2025-01", [candle("2025-01-01T00:00", 11)])
        unwanted = self.archive(
            "raw/2025-01", "2025-01", [candle("2025-01-01T00:00")], "ETHUSDT"
        )
        unwanted.unlink()
        t = tick("2024-12-31T23:55")
        a, b = ("BTCUSDT", t, 2), ("BTCUSDT", t - 1, 4)
        with patch.object(tapes.raw, "_decode", wraps=tapes.raw._decode) as read:
            data = tapes.windows(self.root, [a, b, a])
        self.assertEqual(read.call_count, 2)
        self.assertEqual(list(data), [a, b])
        np.testing.assert_array_equal(data[a][:, 0], [10, 11])
        np.testing.assert_array_equal(data[b][:, 0], [np.nan, 10, 11, np.nan])
        self.assertFalse(np.shares_memory(data[a], data[b]))

    def test_december_transition_and_daily_midnight(self):
        self.archive("raw/2026-11", "2026-11", [candle("2026-11-30T23:55")])
        self.archive(
            "extra/daily",
            "2026-12-01",
            [candle("2026-12-01T00:00", 11), candle("2026-12-01T23:55", 12)],
        )
        self.archive("extra/daily", "2026-12-02", [candle("2026-12-02T00:00", 13)])
        a = ("BTCUSDT", tick("2026-11-30T23:55"), 290)
        b = ("BTCUSDT", tick("2026-12-01T23:55"), 2)
        c = ("ETHUSDT", b[1], 2)
        with patch.object(tapes.daily, "_archive", wraps=tapes.daily._archive) as read:
            data = tapes.windows(self.root, [a, b, c])
        self.assertEqual(read.call_count, 2)
        np.testing.assert_array_equal(data[a][[0, 1, 288, 289], 0], [10, 11, 12, 13])
        self.assertTrue(np.isnan(data[a][2:288]).all())
        np.testing.assert_array_equal(data[b][:, 0], [12, 13])
        self.assertTrue(np.isnan(data[c]).all())

    def test_final_week_respects_two_separate_pins(self):
        self.archive("extra/daily", "2026-12-21", [candle("2026-12-21T23:55")])
        self.archive("stub10/daily", "2026-12-22", [candle("2026-12-22T00:00", 15)])
        key = ("BTCUSDT", tick("2026-12-21T23:55"), 2)
        np.testing.assert_array_equal(
            tapes.windows(self.root, [key])[key][:, 0], [10, 15]
        )
        (self.root / "stub10/daily/download.json").write_bytes(b'{"files":{}}')
        with self.assertRaises(ValueError):
            tapes.windows(self.root, [key])

    def test_full_week_103_crosses_three_snapshots_and_ends_at_21_utc(self):
        self.archive(
            "extra/daily",
            "2026-12-20",
            [candle("2026-12-20T20:55", 9), candle("2026-12-20T21:00", 10)],
        )
        self.archive(
            "stub10/daily",
            "2026-12-26",
            [candle("2026-12-26T21:00", 11), candle("2026-12-26T23:55", 12)],
        )
        self.archive(
            "finish12/daily",
            "2026-12-27",
            [
                candle("2026-12-27T00:00", 13),
                candle("2026-12-27T20:55", 14),
                candle("2026-12-27T21:00", 15),
            ],
        )
        request = ("BTCUSDT", 103 * 2016, 2016)
        data = tapes.windows(self.root, [request])[request]
        self.assertEqual(data.shape, (2016, 9))
        expected = np.full(2016, np.nan)
        expected[[0, 1728, 1763, 1764, 2015]] = [10, 11, 12, 13, 14]
        np.testing.assert_array_equal(data[:, 0], expected)

    def test_missing_december_zip_outside_the_window_does_not_matter(self):
        self.archive("extra/daily", "2026-12-01", [candle("2026-12-01T23:55")])
        gone = self.archive("extra/daily", "2026-12-02", [candle("2026-12-02T00:00")])
        gone.unlink()
        request = ("BTCUSDT", tick("2026-12-01T23:55"), 1)
        data = tapes.windows(self.root, [request])[request]
        self.assertEqual(data[0, 0], 10)

    def test_invalid_window_or_unknown_symbol_rejected_before_decode(self):
        self.assertEqual(tapes.windows(self.root, []), {})
        with patch.object(tapes.raw, "_decode") as read:
            for invalid in (
                ("BTCUSDT", -1, 2),
                ("BTCUSDT", 0, 0),
                ("BTCUSDT", 0, 2017),
                ("BTCUSDT", True, 1),
                ("BTCUSDT", 0, 1.5),
                ("BTCUSDT", 0, np.bool_(True)),
                ("BTCUSDT", 104 * 2016 - 1, 2),
                ("../BTCUSDT", 0, 1),
                ("NEWUSDT", 0, 1),
            ):
                with self.subTest(key=invalid), self.assertRaises(ValueError):
                    tapes.windows(self.root, [("BTCUSDT", 0, 1), invalid])  # type: ignore[arg-type]
            read.assert_not_called()

    def test_changed_manifest_cannot_claim_absence(self):
        self.archive("raw/2024-12", "2024-12", [candle("2024-12-29T21:00")])
        (self.root / "raw/2024-12/download.json").write_bytes(b'{"files":{}}')
        with self.assertRaises(ValueError):
            tapes.windows(self.root, [("BTCUSDT", 0, 1)])

    def test_replacing_zip_and_checksum_together_still_fails(self):
        for folder, period, at in (
            ("raw/2024-12", "2024-12", "2024-12-29T21:00"),
            ("extra/daily", "2026-12-01", "2026-12-01T12:00"),
        ):
            z = self.archive(folder, period, [candle(at)])
            z.write_bytes(z.read_bytes() + b"foreign")
            digest = hashlib.sha256(z.read_bytes()).hexdigest()
            z.with_name(z.name + ".CHECKSUM").write_bytes(
                f"{digest}  {z.name}\n".encode()
            )
            with self.subTest(folder=folder), self.assertRaises(ValueError):
                tapes.windows(self.root, [("BTCUSDT", tick(at), 1)])

    def test_missing_pinned_file_is_an_error(self):
        for folder, period, at in (
            ("raw/2024-12", "2024-12", "2024-12-29T21:00"),
            ("extra/daily", "2026-12-01", "2026-12-01T12:00"),
        ):
            z = self.archive(folder, period, [candle(at)])
            z.unlink()
            with (
                self.subTest(folder=folder),
                self.assertRaises((ValueError, FileNotFoundError)),
            ):
                tapes.windows(self.root, [("BTCUSDT", tick(at), 1)])

    def test_daily_file_for_wrong_date_rejected(self):
        self.archive("extra/daily", "2026-12-01", [candle("2026-12-02T00:00")])
        with self.assertRaises(ValueError):
            tapes.windows(self.root, [("BTCUSDT", tick("2026-12-01T23:55"), 1)])

    def test_v6_uses_original_decision_and_not_the_previous_bar(self):
        self.archive(
            "raw/2024-12",
            "2024-12",
            [
                candle("2024-12-29T21:00", 90),
                candle("2024-12-29T21:05", 100),
                candle("2024-12-29T21:10", 94),
                candle("2024-12-29T21:20", 92),
            ],
        )
        key = ("BTCUSDT", 0, 300)
        data = tapes.windows(self.root, [key])
        result = paths(data[key][:, None, :], np.array([100.0]))
        self.assertEqual(REASONS[result["why"][0]], "stop")
        self.assertEqual(result["entry"][0], 1)
        self.assertEqual(result["exit"][0], 4)
        self.assertEqual(result["in_price"][0], 100)
        self.assertEqual(result["out_price"][0], 92)

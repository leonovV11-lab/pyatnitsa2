"""Synthetic six-day extension checks. No remote access."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import research_launch_daily as daily
import research_launch_extension as ext


class CatalogTests(unittest.TestCase):
    def test_changed_individual_xml_stops_before_file_transfer(self):
        names = [f"A{i:03}USDT" for i in range(794)]
        doc = {
            "fixed_symbols": names,
            "daily_only": [],
            "catalogs": dict.fromkeys(names, "original"),
        }
        content = daily._pack(doc)
        folders = [Path(s + ".xml") for s in names]
        with (
            patch.object(ext, "CATALOG_SHA", daily.launch._digest(content)),
            patch.object(Path, "iterdir", return_value=iter(folders)),
            patch.object(daily.spot, "_read", return_value=content),
            patch.object(
                daily, "_listing", return_value=(True, ("altered", []))
            ) as local,
            patch.object(daily, "_Job") as job,
        ):
            with self.assertRaisesRegex(ValueError, "catalog for A000USDT"):
                ext.fetch(Path("."), 1)
            self.assertIsNone(local.call_args.args[2])
            job.assert_not_called()

    def test_changed_catalog_stops_before_any_download(self):
        with (
            patch.object(daily.spot, "_read", return_value=b"{}"),
            patch.object(daily, "_Job") as job,
        ):
            with self.assertRaisesRegex(ValueError, "catalog"):
                ext.fetch(Path("."), 1)
            job.assert_not_called()

    def test_dates_are_explicit_and_default_is_unchanged(self):
        prefix = daily._prefix("BTCUSDT")
        marker = prefix + "BTCUSDT-5m-2026-12-"
        files = "".join(
            f"<Contents><Key>{marker}{day}.zip{ext}</Key><Size>90</Size></Contents>"
            for day in (21, 22, 26, 27)
            for ext in ("", ".CHECKSUM")
        )
        data = (
            f"<ListBucketResult><Name>data.binance.vision</Name><Prefix>{prefix}</Prefix>"
            f"<Marker>{marker}</Marker><IsTruncated>false</IsTruncated>{files}</ListBucketResult>"
        ).encode()
        with patch.object(daily, "_obtain", return_value=(True, data)):
            _, (_, base) = daily._listing(Path("."), "BTCUSDT", None)
            _, (_, tail) = daily._listing(
                Path("."), "BTCUSDT", None, dates=("2026-12-22", "2026-12-26")
            )
        self.assertEqual([t[1] for t in base], ["2026-12-21"])
        self.assertEqual([t[1] for t in tail], ["2026-12-22", "2026-12-26"])

    def test_direct_decode_cannot_accept_a_foreign_day(self):
        name = "BTCUSDT"
        day = "2026-12-22"
        start = 1797897600000000
        data = f"{start},1,3,1,2,4,{start + 299999999},8,2,2,4,0\n".encode()
        pins = {daily._filename(name, day): "x"}
        parts = Path("."), [(name, day, 100, 100)], pins
        with patch.object(daily, "_archive", return_value=(True, "x", data)):
            with self.assertRaises(ValueError):
                daily._decode(*parts)
            idx, _, _ = daily._decode(*parts, calendar=(*daily.DAYS, day))
            self.assertEqual(idx.tolist(), [21 * 288])
            wrong = "2026-12-23"
            with self.assertRaises(ValueError):
                daily._decode(
                    Path("."),
                    [(name, wrong, 100, 100)],
                    {daily._filename(name, wrong): "x"},
                    calendar=(*daily.DAYS, day, wrong),
                )


class ExtensionTests(unittest.TestCase):
    def test_aligned_window_ends_at_21_utc_and_ignores_later_bars(self):
        self.assertEqual(ext.START_SLOT, 19 * 288 + 21 * 12)
        self.assertEqual(ext.END_SLOT, 25 * 288 + 21 * 12)
        names = ("A", "B", "C", "D")
        old = np.zeros((daily.BARS, 2, 9))
        old[:, :, 3] = np.arange(daily.BARS)[:, None]
        old[:, 0, 0] = 1.5
        ids, x = ext.warm(names, (("A", "C"), old), ("A", "B"))
        self.assertEqual(ids.tolist(), [0, 1, 2])
        self.assertEqual(x.shape, (ext.LENGTH, 3, 9))
        self.assertEqual(x[0, 0, 3], ext.START_SLOT - ext.WEEK)
        self.assertEqual(x[ext.WEEK, 0, 3], ext.START_SLOT)
        boundary = daily.BARS - ext.START_SLOT + ext.WEEK
        self.assertEqual(x[boundary - 1, 0, 3], daily.BARS - 1)
        self.assertTrue(np.isnan(x[:boundary, 1]).all())
        slots = np.array([daily.BARS, ext.END_SLOT - 1, ext.END_SLOT, ext.END_SLOT + 1])
        values = np.array([[i] * 9 for i in (8.0, 9.0, 777.0, 888.0)])
        used = ext.insert(x, 1, slots, values)
        self.assertEqual(used, 2)
        self.assertEqual(x[boundary, 1, 3], 8)
        self.assertEqual(x[ext.WEEK + 1727, 1, 3], 9)
        self.assertTrue(np.isnan(x[ext.WEEK + 1728 :]).all())
        self.assertTrue(np.isnan(x[boundary:, 2]).all())
        with self.assertRaises(ValueError):
            ext.insert(x, 1, np.array([daily.BARS - 1]), values[:1])
        with self.assertRaises(ValueError):
            ext.warm(names, (("A", "Z"), old), ("A", "B"))

    def test_boundary_decision_removed_for_all_aligned_fields(self):
        ticks = np.array([0, 1680, 1728, 1776])
        rows = {
            "tick": ticks,
            "coverage": np.ones((42, 3), np.uint8),
            "asset": np.array([0, 1, 2, 1]),
            "features": np.arange(12).reshape(4, 3),
            "stress_why": np.arange(4),
        }
        out = ext.trim(rows)
        np.testing.assert_array_equal(out["tick"], [0, 1680])
        np.testing.assert_array_equal(out["coverage"][:36], 1)
        np.testing.assert_array_equal(out["coverage"][36:], 0)
        for key in ("asset", "features", "stress_why"):
            np.testing.assert_array_equal(out[key], rows[key][:2])
        self.assertTrue(rows["coverage"].all())

    def test_audited_before_trimming_including_the_cutoff(self):
        names = ("BTCUSDT",)
        ids = np.array([0], dtype=np.int32)
        x = np.full((ext.LENGTH, 1, 9), np.nan)
        x[: ext.WEEK + 1728] = np.array([1, 1.1, 0.9, 1, 10000, 10000, 100, 5000, 5000])
        seen = []

        def audit(w, rows, indices, grid):
            seen.append((w, int(rows["tick"].max())))
            np.testing.assert_array_equal(indices, ids)
            self.assertTrue(np.isnan(grid[ext.WEEK + 1728 :]).all())
            return {"week": "fake"}

        with (
            TemporaryDirectory() as tmp,
            patch.object(ext, "audit_week", side_effect=audit),
        ):
            study = Path(tmp)
            ext.persist(study, names, ids, x, verify=False)
            stored = ext.load_week(study, 103)
            prices = ext.mark_data(study, 103)
            self.assertEqual(int(stored["tick"].max()), 1680)
            self.assertEqual(len(stored["tick"]), 36)
            self.assertFalse(stored["coverage"][36:].any())
            self.assertTrue(np.isnan(prices["marks"][1728:]).all())
            self.assertTrue(np.isfinite(prices["marks"][:1728]).all())
            ext.persist(study, names, ids, x, verify=True)
            x[ext.WEEK + 1728, 0, 3] = 5
            with self.assertRaises(ValueError):
                ext.persist(study, names, ids, x, verify=True)
        self.assertEqual(seen, [(103, 1728), (103, 1728)])

    def test_future_extra_or_unlisted_files_fail_before_decoding(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            symbol = "BTCUSDT"
            targets = [(symbol, d, 3, 2) for d in ext.DATES]
            for _, d, _, _ in targets:
                path = folder / d
                path.mkdir()
                name = daily._filename(symbol, d)
                (path / name).write_bytes(b"zip")
                (path / (name + ".CHECKSUM")).write_bytes(b"ok")
            grouped = ext.grouped(folder, targets)
            self.assertEqual(grouped[symbol], targets)
            extra = folder / ext.DATES[0] / "ignored.zip"
            extra.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                ext.grouped(folder, targets)
            with self.assertRaises(ValueError):
                ext.grouped(folder, [*targets, (symbol, "2026-12-27", 3, 2)])

    def test_previous_pins_and_offline_report_must_match(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = {"week": 103, "sha256": {"panel": "a", "mark": "b"}}
            with self.assertRaises(ValueError):
                ext.check_report(folder, report, verify=True)
            ext.check_report(folder, report, verify=False)
            path = folder / "audit.json"
            captured = path.read_bytes()
            ext.check_report(folder, report, verify=True)
            with self.assertRaises(ValueError):
                ext.check_report(folder, {**report, "week": 102}, verify=True)
            with self.assertRaises(ValueError):
                ext.check_report(folder, {**report, "week": 102}, verify=False)
            self.assertEqual(path.read_bytes(), captured)

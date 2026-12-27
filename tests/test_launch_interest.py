import hashlib
import json
import tempfile
import unittest
import zlib
from contextlib import redirect_stdout
from datetime import UTC, datetime
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import numpy as np

import research_launch_interest as oi


def row(ts="2026-06-24 00:05:00", symbol="BTCUSDT", values="10.00,20.00,1,2,3,4"):
    return f"{ts},{symbol},{values}"


def table(*rows):
    return (",".join(oi.HEADER) + "\n" + "\n".join(rows) + "\n").encode()


def archive(name, raw, member=None):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr(member or name[:-3] + "csv", raw)
    body = buf.getvalue()
    return {
        name: body,
        name + ".CHECKSUM": f"{hashlib.sha256(body).hexdigest()}  {name}\n".encode(),
    }


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(oi, "DAYS", ("2026-06-24", "2026-06-25")))
        self.enterContext(patch.object(oi.launch.time, "sleep"))
        self.disk = self.enterContext(patch.object(oi.shutil, "disk_usage"))
        self.disk.return_value.free = 2_000_000_000
        self.enterContext(
            patch.object(
                oi.spot.PublicFiles, "request", autospec=True, side_effect=self.request
            )
        )
        self.calls = []
        self.files = {}
        for s in oi.SYMBOLS:
            self.files[s] = archive(f"{s}-metrics-2026-06-24.zip", table(row(symbol=s)))

    def request(self, client, path, limit):
        self.assertEqual(client.host, "s3-ap-northeast-1.amazonaws.com")
        self.calls.append(path)
        query = parse_qs(urlsplit(path).query)
        if query:
            prefix = query["prefix"][0]
            s = prefix.split("/")[5]
            self.assertEqual(
                prefix, f"data/futures/um/daily/metrics/{s}/{s}-metrics-2026-06-"
            )
            self.assertEqual(urlsplit(path).path, "/data.binance.vision")
            base = prefix.rsplit("/", 1)[0]
            items = "".join(
                f"<Contents><Key>{base}/{key}</Key><Size>{len(data)}</Size></Contents>"
                for key, data in sorted(self.files[s].items())
            )
            body = f"<ListBucketResult><Name>data.binance.vision</Name><Prefix>{prefix}</Prefix><Marker/><IsTruncated>false</IsTruncated>{items}</ListBucketResult>".encode()
        else:
            key = path.rsplit("/", 1)[-1]
            s = key.split("-")[0]
            self.assertEqual(
                path, f"/data.binance.vision/data/futures/um/daily/metrics/{s}/{key}"
            )
            body = self.files[s][key]
        self.assertLessEqual(len(body), limit)
        return body

    def fetch(self):
        return oi.fetch(self.root, workers=1)

    def test_fetch_only_published_metrics_and_resume(self):
        self.fetch()
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(len(self.calls), len(set(self.calls)))
        doc = json.loads((self.root / "catalogs.json").read_bytes())
        self.assertEqual(doc["absent"]["BTCUSDT"], ["2026-06-25"])
        pins = json.loads((self.root / "download.json").read_bytes())["files"]
        self.assertEqual(len(pins), 2)
        self.assertIn("sha256", pins["BTCUSDT-metrics-2026-06-24.zip"])
        self.calls.clear()
        self.fetch()
        self.assertFalse(self.calls)

    def test_missing_checksum_or_foreign_key_stops(self):
        s = "BTCUSDT"
        self.files[s].pop(s + "-metrics-2026-06-24.zip.CHECKSUM")
        with self.assertRaises(ValueError):
            self.fetch()
        self.files[s] = self.files["ETHUSDT"]
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(any(".zip" in u for u in self.calls))

    def test_reject_archive_member_or_changed_hash(self):
        s = "BTCUSDT"
        key = s + "-metrics-2026-06-24.zip"
        self.files[s] = archive(key, table(row()), "../bad.csv")
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(list(self.root.rglob("*.zip")))
        with tempfile.TemporaryDirectory() as d:
            self.files[s] = archive(key, table(row()))
            self.files[s][key] = b"x" * len(self.files[s][key])
            with self.assertRaises(ValueError):
                oi.fetch(Path(d), workers=1)

    def test_budget_threads_and_http_stop(self):
        for n in (0, 9):
            with self.assertRaises(ValueError):
                oi.fetch(self.root, workers=n)
        self.disk.return_value.free = 999_999_999
        with self.assertRaises(oi.spot.AccessStopped):
            self.fetch()
        self.assertFalse(self.calls)
        self.disk.return_value.free = 2_000_000_000
        with patch.object(
            oi.spot.PublicFiles,
            "request",
            side_effect=oi.spot.AccessStopped("HTTP 429"),
        ) as get:
            with self.assertRaises(oi.spot.AccessStopped):
                self.fetch()
            get.assert_called_once()
        with patch.object(oi, "LIMIT", 10), self.assertRaises(oi.spot.AccessStopped):
            self.fetch()
        self.assertFalse(list(self.root.rglob("*.xml")))

    def test_offline_verify_load_and_modified_chunk(self):
        self.fetch()
        self.calls.clear()
        report = oi.verify(self.root)
        self.assertTrue(report["ok"])
        self.assertEqual(report, oi.verify(self.root))
        self.assertEqual(report["symbols"]["BTCUSDT"]["absent_days"], ["2026-06-25"])
        with self.assertRaises(ValueError):
            oi.load_extra(self.root, "BTCUSDT")
        a = oi.load(self.root, "BTCUSDT")
        self.assertEqual(a.shape, (1, 7))
        self.assertEqual(a.dtype, np.float64)
        np.testing.assert_equal(a[0, 1:], [10, 20, 1, 2, 3, 4])
        with self.assertRaises(ValueError):
            oi.load(self.root, "../BTCUSDT")
        (self.root / "BTCUSDT.f64.zlib").write_bytes(b"x")
        with self.assertRaises(ValueError):
            oi.load(self.root, "BTCUSDT")
        with self.assertRaises(ValueError):
            oi.verify(self.root)
        self.assertFalse(self.calls)

    def test_separate_tail_reuses_immutable_pages_without_accessing_future(self):
        with (
            patch.object(oi, "TAIL", ("2026-06-26",)),
            tempfile.TemporaryDirectory() as out,
        ):
            for s in oi.SYMBOLS:
                for day in ("26", "27"):
                    self.files[s].update(
                        archive(
                            f"{s}-metrics-2026-06-{day}.zip",
                            table(row(f"2026-06-{day} 00:00:00", symbol=s)),
                        )
                    )
            self.fetch()
            oi.verify(self.root)
            self.assertFalse(any("26.zip" in u or "27.zip" in u for u in self.calls))
            saved = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
            self.calls.clear()
            oi.fetch(Path(out), workers=1, extra=True, seed=self.root)
            self.assertEqual(len(self.calls), 4)
            self.assertTrue(all("26.zip" in u for u in self.calls))
            self.calls.clear()
            oi.verify(Path(out), extra=True)
            self.assertEqual(oi.load_extra(Path(out), "BTCUSDT").shape, (1, 7))
            with self.assertRaises(ValueError):
                oi.load(Path(out), "BTCUSDT")
            self.assertFalse(self.calls)
            self.assertEqual(
                saved, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
            )

    def test_wrong_scope_cannot_mutate_pinned_snapshot(self):
        self.fetch()
        saved = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.calls.clear()
        with (
            patch.object(oi, "DAYS", ("2026-05-01", "2026-06-24", "2026-06-25")),
            self.assertRaises(ValueError),
        ):
            self.fetch()
        self.assertFalse(self.calls)
        self.assertEqual(
            saved, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        )

    def test_missing_zip_request_only_and_checked_against_original_pin(self):
        self.fetch()
        key = "BTCUSDT-metrics-2026-06-24.zip"
        path = self.root / "BTCUSDT" / key
        path.unlink()
        self.calls.clear()
        self.fetch()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0].endswith(key))
        path.unlink()
        checksum = path.with_suffix(".zip.CHECKSUM")
        checksum.write_bytes(b"0" * 64 + checksum.read_bytes()[64:])
        self.calls.clear()
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(self.calls)

    def test_modified_manifest_or_raw_fails_verify(self):
        self.fetch()
        self.calls.clear()
        oi.verify(self.root)
        for path in (
            self.root / "download.json",
            self.root / "catalogs.json",
            self.root / "verification.json",
            next(self.root.rglob("*.zip")),
        ):
            old = path.read_bytes()
            path.write_bytes(old[:-1])
            with self.assertRaises(ValueError):
                oi.verify(self.root)
            path.write_bytes(old)
        self.assertFalse(self.calls)

    def test_loader_rejects_false_per_field_coverage(self):
        self.fetch()
        report = oi.verify(self.root)
        report["symbols"]["BTCUSDT"]["missing"]["sum_open_interest"] = 1
        (self.root / "verification.json").write_bytes(oi.public._pack(report))
        with self.assertRaises(ValueError):
            oi.load(self.root, "BTCUSDT")

    def test_main_and_tail_have_separate_disk_budgets(self):
        with self.assertRaises(oi.spot.AccessStopped):
            oi._Job(self.root, extra=True).check(1_000_001)
        with self.assertRaises(oi.spot.AccessStopped):
            oi._Job(self.root).check(59_000_001)
        self.assertFalse(self.calls)


class SeriesTests(unittest.TestCase):
    days = ("2026-06-24", "2026-06-25")

    def series(self, raw1, raw2=None):
        return oi._series(
            "BTCUSDT",
            list(
                zip(self.days, [raw1] if raw2 is None else [raw1, raw2], strict=False)
            ),
            self.days,
        )

    def test_conflicting_midnight_and_equal_repeats_entirely_removed(self):
        midnight = "2026-06-25 00:00:00"
        later = "2026-06-25 00:05:00"
        a, info = self.series(
            table(row(midnight), row("2026-06-24 23:55:00"), row(), row()),
            table(row(later), row(midnight, values="10.0000000000000001,20,1,2,3,4")),
        )
        self.assertEqual(a.shape, (2, 7))
        self.assertEqual(info["excluded_duplicate_rows"], 4)
        self.assertEqual(len(info["duplicates"]), 2)
        self.assertEqual([d["conflict"] for d in info["duplicates"]], [False, True])
        self.assertEqual(info["duplicates"][1]["days"], list(self.days))
        self.assertEqual(int(a[1, 0] - a[0, 0]), 600)
        self.assertEqual(info["unordered_days"], ["2026-06-24", "2026-06-25"])

    def test_keep_source_utc_seconds_and_distinct_labels_even_if_values_equal(self):
        a, info = self.series(
            table(row("2026-06-24 23:55:00"), row("2026-06-24 02:35:02")),
            table(row("2026-06-25 00:00:00"), row("2026-06-26 00:00:00")),
        )
        first = int(datetime(2026, 6, 24, 2, 35, 2, tzinfo=UTC).timestamp())
        self.assertEqual(a[0, 0], first)
        self.assertEqual(info["off_grid_seconds"], [first])
        self.assertEqual(len(info["identical_neighbors"]), 1)
        self.assertEqual(info["outside_window"], 1)
        self.assertEqual(a.shape, (3, 7))
        self.assertTrue(np.all(np.diff(a[:, 0]) > 0))

    def test_missing_negative_nonfinite_and_partial_metrics(self):
        a, info = self.series(
            table(
                row(values="10,,NaN,-1,inf,0"),
                row("2026-06-24 00:10:00", values="0,5,1,2,3,-3"),
            )
        )
        np.testing.assert_equal(a[0, 1:], [10, np.nan, np.nan, np.nan, np.nan, 0])
        self.assertTrue(np.isnan(a[1, 1]) and np.isnan(a[1, 6]))
        self.assertEqual(sum(info["missing"].values()), 2)
        self.assertEqual(sum(info["invalid"].values()), 4)
        self.assertEqual(info["incomplete_rows"], 2)

    def test_bounded_zlib_has_one_member_of_exact_size(self):
        raw = bytes(56)
        good = zlib.compress(raw)
        self.assertEqual(oi._unpack(good, 1, self.days), raw)
        for blob in (
            zlib.compress(bytes(10000)),
            good + b"x",
            good[:-1],
            good + good,
            b"bad",
        ):
            with self.assertRaises(ValueError):
                oi._unpack(blob, 1, self.days)
        for n in (-1, True, 10**10):
            with self.assertRaises(ValueError):
                oi._unpack(good, n, self.days)

    def test_structural_errors(self):
        for raw in (
            table(row(symbol="ETHUSDT")),
            table(row("2026-06-23 01:00:00")),
            table(row("2026-06-25 00:05:00")),
            table(row("bad")),
            table("short"),
            table(row()).replace(b"sum_open_interest,", b"other,"),
        ):
            with self.assertRaises(ValueError):
                self.series(raw)

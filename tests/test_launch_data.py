import hashlib
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import research_launch_data as launch


def archive(symbol, month, rows=("placeholder",)):
    name = f"{symbol}-5m-{month}.zip"
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        z.writestr(name[:-3] + "csv", "\n".join(rows) + "\n")
    body = buffer.getvalue()
    return {
        name: body,
        name + ".CHECKSUM": f"{hashlib.sha256(body).hexdigest()}  {name}\n".encode(),
    }


def candle(month="2024-09", bar=0, scale=1000, offset=0, close_offset=0):
    start = int(datetime.fromisoformat(month + "-01").replace(tzinfo=UTC).timestamp())
    t = (start + 300 * bar) * scale + offset
    return f"{t},1,3,1,2,4,{t + 300 * scale - 1 + close_offset},8,2,2,4,0"


def listing(symbol, files):
    prefix = launch.PREFIX + symbol + "/5m/"
    body = "".join(
        f"<Contents><Key>{prefix}{k}</Key><Size>{len(files[k])}</Size></Contents>"
        for k in sorted(files)
    )
    return (
        f"<ListBucketResult><Name>data.binance.vision</Name><Prefix>{prefix}</Prefix>"
        f"<Marker/><MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated>{body}</ListBucketResult>"
    ).encode()


class LaunchTests(unittest.TestCase):
    def test_broken_download_stops_next_worker_before_coordinator_polls(self):
        # A single fast worker can drain the queue before as_completed runs.
        from concurrent.futures import Future

        class Immediate:
            @staticmethod
            def submit(action, name):
                f = Future()
                try:
                    f.set_result(action(name))
                except ValueError as exc:
                    f.set_exception(exc)
                return f

        visited = []

        def task(name):
            visited.append(name)
            if name == "bad":
                raise ValueError("bad checksum")
            return False, name

        queue = launch._Fetch(self.root)
        with self.assertRaisesRegex(ValueError, "bad checksum"):
            queue.run(Immediate(), "archive", ["bad", "other", "third"], task)
        self.assertEqual(visited, ["bad"])
        self.assertTrue(queue.client.stop.is_set())

    def setUp(self):
        # Synthetic files are tiny. Simulate free space even on a busy CI disk.
        disk = self.enterContext(patch.object(launch.shutil, "disk_usage"))
        disk.return_value.free = launch.RESERVE + 12_000_000
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        self.files = {
            "BTCUSDT": archive("BTCUSDT", "2024-09") | archive("BTCUSDT", "2024-11"),
            "ETHUSDT": {},
        }
        self.calls = []
        self.enterContext(
            patch.object(launch.PublicFiles, "request", side_effect=self.request)
        )

    def request(self, path, limit):
        self.calls.append(path)
        if path == "/data.binance.vision?delimiter=/&prefix=" + launch.PREFIX:
            prefixes = "".join(
                f"<CommonPrefixes><Prefix>{launch.PREFIX}{k}/</Prefix></CommonPrefixes>"
                for k in sorted(self.files)
            )
            return (
                f"<ListBucketResult><Name>data.binance.vision</Name><Prefix>{launch.PREFIX}</Prefix>"
                f"<Marker/><Delimiter>/</Delimiter><IsTruncated>false</IsTruncated>{prefixes}</ListBucketResult>"
            ).encode()
        for s, files in self.files.items():
            prefix = launch.PREFIX + s + "/5m/"
            if path == "/data.binance.vision?prefix=" + prefix:
                self.assertEqual(limit, 1200000)
                return listing(s, files)
            if path.startswith("/data.binance.vision/" + prefix):
                return files[path.split("/")[-1]]
        raise AssertionError(path)

    def fetch(self, start="2024-09", end="2024-09"):
        return launch.fetch(self.root, start, end, workers=2)

    def test_resume_without_requerying_catalogs_or_absent_pairs(self):
        self.fetch()
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(launch.catalog(self.root, "2024-09"), ("BTCUSDT",))
        self.calls.clear()
        self.fetch(end="2024-11")
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(all("2024-11.zip" in p for p in self.calls))
        self.assertEqual(launch.catalog(self.root, "2024-10"), ())
        self.calls.clear()
        self.fetch(end="2024-11")
        self.assertEqual(self.calls, [])
        self.assertTrue((self.root / "2024-11" / "BTCUSDT-5m-2024-11.zip").is_file())

    def test_corrupted_cached_copy_is_not_silently_accepted(self):
        self.fetch()
        (self.root / "2024-09" / "BTCUSDT-5m-2024-09.zip").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.fetch()

    def test_truncated_or_foreign_listing(self):
        raw = listing("BTCUSDT", self.files["BTCUSDT"])
        for data in (
            raw.replace(b"false", b"true"),
            raw.replace(b"BTCUSDT-5m", b"../BTCUSDT-5m"),
            raw.replace(b"BTCUSDT/", b"ETHUSDT/"),
        ):
            with self.assertRaises(ValueError):
                launch._listing("BTCUSDT", data)

    def test_stop_on_space_constraint(self):
        with patch.object(launch.shutil, "disk_usage") as disk:
            disk.return_value.free = launch.RESERVE - 1
            with self.assertRaises(launch.AccessStopped):
                self.fetch()
        self.assertEqual(self.calls, [])

    def test_invalid_range_and_symbol(self):
        for start, end in (
            ("2024-08", "2024-09"),
            ("2026-01", "2026-12"),
            ("2024-10", "2024-09"),
            ("2024-9", "2024-10"),
        ):
            with self.assertRaises(ValueError):
                self.fetch(start, end)
        with self.assertRaises(ValueError):
            launch._prefix("../BTCUSDT")
        self.assertEqual(self.calls, [])

    def store(self, month, rows, symbol="BTCUSDT"):
        folder = self.root / month
        folder.mkdir(exist_ok=True)
        for p, data in archive(symbol, month, rows).items():
            (folder / p).write_bytes(data)

    def test_native_ms_and_microsecond_times_and_sparse_indexes(self):
        for month, scale, last in (
            ("2024-09", 1000, 8639),
            ("2025-01", 1000000, 8927),
            ("2026-02", 1000000, 8063),
        ):
            with self.subTest(month=month):
                self.store(
                    month,
                    [candle(month, k, scale) for k in [0, 4, last]],
                    "币安人生USDT",
                )
                idx, values = launch.read_month(self.root, "币安人生USDT", month)
                self.assertEqual(idx.dtype, np.dtype("int64"))
                np.testing.assert_array_equal(idx, [0, 4, last])
                self.assertEqual(values.shape, (3, 9))
                self.assertEqual(values.dtype, np.dtype("float64"))
                np.testing.assert_array_equal(values[0], [1, 3, 1, 2, 4, 8, 2, 2, 4])
        self.assertEqual(self.calls, [])

    def test_malformed_dates_mixed_precision_duplicates_and_prices(self):
        original = candle()
        for rows in (
            [candle(bar=-1)],
            [candle(bar=8640)],
            [candle(offset=1)],
            [candle(close_offset=1)],
            [candle(scale=1000000, offset=1)],
            [candle(scale=1000000, close_offset=-1)],
            [original, candle(bar=1, scale=1000000)],
            [candle(bar=2), original],
            [original, original],
            [original.replace(",1,3,1,2,4,", ",1,3,1,4,4,")],
            [original.replace(",8,2,2,4,0", ",8,1.5,2,4,0")],
            [original.replace(",8,2,2,4,0", ",17,2,2,4,0")],
            [original.replace(",8,2,2,4,0", ",8,2,9,4,0")],
            [original + ",1"],
            [original.replace("0000,", "00000,")],
            [original, "", candle(bar=2)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.store("2024-09", rows)
                launch.read_month(self.root, "BTCUSDT", "2024-09")
        with self.assertRaises(ValueError):
            launch.read_month(self.root, "../BTCUSDT", "2024-09")

    def test_cli_verification_writes_offline_coverage_for_each_month(self):
        idle = (
            candle(bar=2)
            .replace(",1,3,1,2,4,", ",2,2,2,2,0,")
            .replace(",8,2,2,4,0", ",0,0,0,0,0")
        )
        self.files["BTCUSDT"] = archive(
            "BTCUSDT", "2024-09", [candle(), idle]
        ) | archive("BTCUSDT", "2024-10", [candle("2024-10")])
        self.fetch(end="2024-10")
        self.calls.clear()
        self.assertEqual(
            launch.main(
                ["verify", str(self.root), "--start", "2024-09", "--end", "2024-10"]
            ),
            0,
        )
        self.assertEqual(self.calls, [])
        report = json.loads((self.root / "2024-09" / "verification.json").read_bytes())
        self.assertTrue(report["ok"])
        self.assertEqual(report["symbols"], ["BTCUSDT"])
        self.assertEqual(report["absent"], ["ETHUSDT"])
        self.assertEqual(report["rows"], 2)
        self.assertEqual(report["gap_rows"], 8638)
        self.assertEqual(report["zero_volume_rows"], 1)
        self.assertEqual(report["coverage"]["observed"][:4], [1, 0, 1, 0])
        self.assertEqual(report["files"]["BTCUSDT"]["gaps"], [[1, 2], [3, 8640]])
        self.assertEqual(len(report["manifest_sha256"]), 64)
        self.assertEqual(
            json.loads((self.root / "2024-10" / "verification.json").read_bytes())[
                "bars"
            ],
            8928,
        )

    def test_zip_and_checksum_pair_swapped_together_fails_attestation(self):
        self.files["BTCUSDT"] = archive("BTCUSDT", "2024-09", [candle()])
        self.fetch()
        self.store("2024-09", [candle(bar=1)])
        with self.assertRaises(ValueError):
            launch.read_month(self.root, "BTCUSDT", "2024-09")
        with self.assertRaises(ValueError):
            self.fetch()
        result = launch.verify(self.root, "2024-09", "2024-09")
        self.assertFalse(result["2024-09"]["ok"])

    def test_offline_mode_rejects_incomplete_listing_or_inventory(self):
        self.fetch()
        p = self.root / "catalogs" / "BTCUSDT.xml"
        p.write_bytes(listing("BTCUSDT", {}))
        self.calls.clear()
        with self.assertRaises(ValueError):
            launch.catalog(self.root, "2024-09")
        self.assertEqual(self.calls, [])

    def test_interrupted_catalog_stops_and_resumes_with_only_missing_objects(self):
        denied = "/data.binance.vision?prefix=" + launch.PREFIX + "ETHUSDT/5m/"

        def interrupt(path, limit):
            if path == denied:
                raise launch.AccessStopped("HTTP 429")
            return self.request(path, limit)

        with (
            patch.object(launch.PublicFiles, "request", side_effect=interrupt),
            self.assertRaisesRegex(launch.AccessStopped, "429"),
        ):
            launch.fetch(self.root, "2024-09", "2024-09", workers=1)
        self.assertTrue((self.root / "catalogs" / "BTCUSDT.xml").exists())
        self.assertFalse((self.root / "catalogs.json").exists())
        self.calls.clear()
        self.fetch()
        self.assertEqual(self.calls[0], denied)
        self.assertEqual(len(self.calls), 3)
        (self.root / "2024-09" / "BTCUSDT-5m-2024-09.zip").unlink()
        self.calls.clear()
        self.fetch()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0].endswith(".zip"))

    def test_incomplete_checksum_pair_is_not_recorded_as_absent(self):
        self.files["BTCUSDT"].pop("BTCUSDT-5m-2024-09.zip.CHECKSUM")
        with self.assertRaisesRegex(ValueError, "missing ZIP or checksum"):
            self.fetch()
        self.assertFalse((self.root / "2024-09" / "download.json").exists())

    def test_rejects_catalog_with_conflicting_markers_or_sizes(self):
        raw = listing("BTCUSDT", self.files["BTCUSDT"])
        for data in (
            raw.replace(b"<Marker/>", b"<Marker/><Marker>x</Marker>"),
            raw.replace(b"<MaxKeys>1000", b"<MaxKeys>2"),
            raw.replace(b"</Size>", b"</Size><Size>2</Size>", 1),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                launch._listing("BTCUSDT", data)

    def test_rejected_index_does_not_leave_successful_reports(self):
        self.files["BTCUSDT"] = archive("BTCUSDT", "2024-09", [candle()])
        self.fetch()
        self.assertTrue(launch.verify(self.root, "2024-09", "2024-09")["2024-09"]["ok"])
        (self.root / "index.json").write_bytes(b"{}")
        self.assertNotEqual(
            launch.main(
                ["verify", str(self.root), "--start", "2024-09", "--end", "2024-09"]
            ),
            0,
        )
        self.assertFalse(
            json.loads((self.root / "2024-09" / "verification.json").read_bytes())["ok"]
        )

    def test_path_guard_prevents_redirected_writes_and_reads(self):
        with patch.object(Path, "is_junction", return_value=True):
            with self.assertRaises(ValueError):
                self.fetch()
            with self.assertRaises(ValueError):
                launch.read_month(self.root, "BTCUSDT", "2024-09")
        self.assertEqual(self.calls, [])

    def test_only_pinned_incomplete_last_row_is_quarantined(self):
        month = "2026-11"
        good = [candle(month, i, 1_000_000) for i in range(613)]
        tail = candle(month, 613, 1_000_000, close_offset=74_476_438 - 299_999_999)
        body = ("\n".join([*good, tail]) + "\n").encode()
        with self.assertRaisesRegex(ValueError, "clock"):
            launch._parse(body, month)
        with patch.object(
            launch, "INCOMPLETE_NOVEMBER", hashlib.sha256(body).hexdigest()
        ):
            skipped = []
            idx, x = launch._parse(body, month, partial=skipped)
            self.assertEqual(skipped, [613])
            np.testing.assert_array_equal(idx, np.arange(613))
            self.assertEqual(x.shape, (613, 9))
            with self.assertRaisesRegex(ValueError, "clock"):
                launch._parse(body.replace(b"74476438", b"74476437"), month)
            self.store(month, [*good, tail])
            with self.assertRaisesRegex(ValueError, "asset"):
                launch.read_month(self.root, "BTCUSDT", month)

    def test_decode_days_in_december_without_enabling_a_monthly_fetch(self):
        raw = candle("2026-12", 12, 1_000_000).encode()
        indices, _ = launch._parse(raw, "2026-12")
        self.assertEqual(indices.tolist(), [12])
        with self.assertRaises(ValueError):
            launch._name("BTCUSDT", "2026-12")
        with self.assertRaises(ValueError):
            launch._parse(raw, "2027-01")

    def test_one_terminal_millisecond_precision_close(self):
        regular = candle("2025-02", 0, 1_000_000)
        terminal = candle("2025-02", 1, 1_000_000, close_offset=-999)
        raw = (regular + "\n" + terminal).encode()
        report = []
        idx, rows = launch._parse(raw, "2025-02", terminal=report)
        self.assertEqual(report, [1])
        self.assertEqual(idx.tolist(), [0, 1])
        self.assertEqual(rows.shape, (2, 9))
        gap = raw + b"\n" + candle("2025-02", 86, 1_000_000).encode()
        self.assertEqual(launch._parse(gap, "2025-02")[0].tolist(), [0, 1, 86])
        for invalid in (
            raw + b"\n" + candle("2025-02", 2, 1_000_000).encode(),
            candle("2025-02", 1, 1_000_000, close_offset=-998).encode(),
            candle("2025-02", 28 * 288 - 1, 1_000_000, close_offset=-999).encode(),
        ):
            with self.assertRaisesRegex(ValueError, "clock"):
                launch._parse(invalid, "2025-02")

    def test_repeated_block_equals_source_exactly_or_fails(self):
        month = "2026-02"
        rows = [candle(month, i, 1_000_000) for i in range(28 * 288)]
        doubled = rows[:2894] + rows[2880:2894] + rows[2894:]
        dup = []
        idx, _ = launch._parse(
            ("\n".join(doubled) + "\n").encode(), month, duplicates=dup
        )
        np.testing.assert_array_equal(idx, np.arange(28 * 288))
        self.assertEqual(dup, list(range(2880, 2894)))
        doubled[2896] = doubled[2896].replace(",2,4,", ",3,4,", 1)
        with self.assertRaises(ValueError):
            launch._parse("\n".join(doubled).encode(), month, duplicates=[])
        with self.assertRaises(ValueError):
            launch._parse("\n".join(rows[:2] + rows[:1]).encode(), month, duplicates=[])

    def test_entire_microsecond_month(self):
        rows = [candle("2025-01", i, 1000000) for i in range(31 * 288)]
        self.store("2025-01", rows)
        idx, data = launch.read_month(self.root, "BTCUSDT", "2025-01")
        np.testing.assert_array_equal(idx, np.arange(8928))
        self.assertEqual(data.shape, (8928, 9))

    def test_month_sets_timestamp_unit_even_if_the_entire_file_is_consistent(self):
        for month, scale in (
            ("2024-12", 1000),
            ("2025-01", 1000000),
            ("2026-11", 1000000),
        ):
            with self.subTest(month=month):
                idx, _ = launch._parse(candle(month, scale=scale).encode(), month)
                self.assertEqual(idx.tolist(), [0])
                wrong = 1000 if scale == 1000000 else 1000000
                with self.assertRaisesRegex(ValueError, "timestamp"):
                    launch._parse(candle(month, scale=wrong).encode(), month)
        for row in (
            candle("2025-01", scale=1000000, offset=1),
            candle("2025-01", scale=1000000, close_offset=-1),
        ):
            with self.assertRaisesRegex(ValueError, "clock"):
                launch._parse(row.encode(), "2025-01")

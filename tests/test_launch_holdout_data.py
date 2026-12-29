"""Synthetic G and H archives, including HTTPS retries and interrupted writes."""

from __future__ import annotations

import hashlib
import http.client
import json
import unittest
from calendar import monthrange
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from datetime import UTC, datetime
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import numpy as np

import research_launch_data as raw
import research_launch_holdout_data as hold

MONTH = "2024-02"
SYMBOL = "BTCUSDT"
NAME = f"{SYMBOL}-5m-{MONTH}.zip"


def pair(symbol=SYMBOL, *, member=None, duplicate=False, month=MONTH):
    name = f"{symbol}-5m-{month}.zip"
    first = int(datetime.fromisoformat(month + "-01T00:00+00:00").timestamp()) * 1000
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        lines = []
        for slot in (0, 0 if duplicate else 8351):
            at = first + slot * 300000
            lines.append(f"{at},1,3,1,2,4,{at + 299999},8,2,2,4,0\n")
        z.writestr(member or name[:-3] + "csv", "".join(lines))
    body = buf.getvalue()
    return {
        name: body,
        name + ".CHECKSUM": f"{hashlib.sha256(body).hexdigest()}  {name}\n".encode(),
    }


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dest = self.root / "holdout13"
        self.folder = self.dest / "raw" / MONTH
        self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(
            patch(
                "socket.socket.connect", side_effect=AssertionError("network forbidden")
            )
        )
        self.enterContext(
            patch.object(raw.shutil, "disk_usage")
        ).return_value.free = 3_000_000_000
        self.enterContext(patch.object(hold.time, "sleep"))
        self.enterContext(patch.multiple(hold, MONTHS=(MONTH,), SYMBOLS=2, ARCHIVES=1))
        self.inventory = self.enterContext(patch.object(raw, "_inventory"))
        self.objects = pair()
        self.size = self.enterContext(
            patch.object(hold, "SOURCE_BYTES", sum(map(len, self.objects.values())))
        )
        self.set_inventory()
        self.request = self.enterContext(
            patch.object(http.client.HTTPSConnection, "request", autospec=True)
        )
        self.reply = self.enterContext(
            patch.object(http.client.HTTPSConnection, "getresponse", autospec=True)
        )
        self.request.side_effect = self.send
        self.reply.side_effect = self.response
        self.calls = []
        self.status = 200

    def set_inventory(self):
        self.inventory.return_value = (
            {
                SYMBOL: ("", {name: len(data) for name, data in self.objects.items()}),
                "OLDUSDT": ("", {}),
            },
            hold.CATALOG,
        )

    def send(self, connection, method, path):
        self.assertEqual((connection.host, method), (raw.HOST, "GET"))
        prefix = f"/data.binance.vision/data/spot/monthly/klines/{SYMBOL}/5m/"
        self.assertTrue(path.startswith(prefix))
        name = path.removeprefix(prefix)
        self.assertIn(name, self.objects)
        self.calls.append(name)
        connection.test_name = name

    def response(self, connection):
        reply = MagicMock()
        result = reply.__enter__.return_value
        result.status = self.status
        result.length = 0
        result.read.side_effect = lambda amount: self.objects[connection.test_name][
            :amount
        ]
        return reply

    def test_h_calendar_allows_decoding_only_for_the_nine_months(self):
        expected = tuple(f"2022-{i:02}" for i in range(7, 13)) + (
            "2023-01",
            "2023-02",
            "2023-03",
        )
        self.assertEqual(hold.H_MONTHS, expected)
        for m in expected:
            year, month = map(int, m.split("-"))
            first = int(datetime(year, month, 1, tzinfo=UTC).timestamp())
            count = monthrange(year, month)[1] * 288
            self.assertEqual(raw._calendar(m), (first, count))
            at = (first + (count - 1) * 300) * 1000
            final = f"{at},1,3,1,2,4,{at + 299999},8,2,2,4,0\n".encode()
            np.testing.assert_array_equal(raw._parse(final, m)[0], [count - 1])
            with self.assertRaises(ValueError):
                raw._months(m, m)
        for wrong in ("2022-06", "2022-7", "2023-04"):
            with self.assertRaises(ValueError):
                raw._calendar(wrong)

    def test_h_series_is_isolated_and_default_g_remains_byte_identical(self):
        g = hold.collect(self.root)
        old = {
            p.relative_to(self.dest): p.read_bytes()
            for p in self.dest.rglob("*")
            if p.is_file()
        }
        month = "2022-07"
        extra = pair(month=month)
        name = f"{SYMBOL}-5m-{month}.zip"
        self.objects.update(extra)
        self.set_inventory()
        self.calls.clear()
        with patch.multiple(
            hold,
            H_MONTHS=(month,),
            H_ARCHIVES=1,
            H_SOURCE_BYTES=sum(map(len, extra.values())),
            H_ZIP_BYTES=len(extra[name]),
        ):
            plan = hold.plan(self.root, series="H")
            self.assertEqual(plan["zip_bytes"], len(extra[name]))
            self.assertEqual(plan["source_bytes"], sum(map(len, extra.values())))
            self.assertFalse((self.root / "holdout16").exists())
            h = hold.collect(self.root, series="H")
            self.assertEqual(self.calls, [name + ".CHECKSUM", name])
            self.assertEqual(h["attempts"], 2)
            self.assertTrue((self.root / "holdout16" / "raw" / month / name).is_file())
            self.assertEqual(
                hold.verify(self.root, series="H")["source_sha256"], h["source_sha256"]
            )
            self.assertEqual(
                hold.verify(self.root)["source_sha256"], g["source_sha256"]
            )
            current = hold.Archive(
                self.root, series="H", source_sha256=h["source_sha256"]
            )
            self.assertEqual(
                hold.names(self.root, series="H"), hold.Archive(self.root).names
            )
            self.assertEqual(next(current.items(month))[0], SYMBOL)
            self.assertEqual(
                next(hold.items(self.root, month, SYMBOL, series="H"))[0], SYMBOL
            )
            with self.assertRaises(ValueError):
                list(current.items(MONTH))
            with self.assertRaises(ValueError):
                list(hold.Archive(self.root).items(month))
            with self.assertRaises(ValueError):
                hold.Archive(self.root, series="H", source_sha256=g["source_sha256"])
            with (
                patch.object(hold, "H_ZIP_BYTES", len(extra[name]) + 1),
                self.assertRaises(ValueError),
            ):
                hold.plan(self.root, series="H")
        self.assertEqual(
            old,
            {
                p.relative_to(self.dest): p.read_bytes()
                for p in self.dest.rglob("*")
                if p.is_file()
            },
        )

    def test_unknown_series_rejected_before_creating_a_directory(self):
        for series in ("h", "../holdout13", "A", ""):
            with self.subTest(series=series), self.assertRaises(ValueError):
                hold.collect(self.root, series=series)
        self.request.assert_not_called()
        self.assertFalse(any(self.root.iterdir()))

    def test_plan_local_only_sorted_names_and_exact_inventory(self):
        plan = hold.plan(self.root)
        self.assertEqual(plan["archives"], 1)
        self.assertEqual(plan["source_bytes"], self.size)
        self.assertEqual(hold.names(self.root), (SYMBOL, "OLDUSDT"))
        self.assertFalse(self.dest.exists())
        self.request.assert_not_called()
        inv, _ = self.inventory.return_value
        for missing in (NAME, NAME + ".CHECKSUM"):
            with (
                self.subTest(missing=missing),
                patch.dict(inv[SYMBOL][1], {}, clear=False),
            ):
                del inv[SYMBOL][1][missing]
                with self.assertRaises(ValueError):
                    hold.plan(self.root)
        self.inventory.return_value = (inv, "0" * 64)
        with self.assertRaises(ValueError):
            hold.plan(self.root)

    def test_short_candle_exclusion_requires_exact_file_clock_and_gap(self):
        first = 1706745600000

        def line(slot, span=300000):
            at = first + 300000 * slot
            return f"{at},1,3,1,2,4,{at + span - 1},8,2,2,4,0\n".encode()

        partial = line(0) + line(1, 60000) + line(4)
        key = (SYMBOL, MONTH)
        clock = ((1, first + 300000, first + 359999),)
        spec = {key: (raw._digest(partial), clock)}
        with patch.dict(hold._PARTIALS, spec):
            data, log = hold._complete(SYMBOL, MONTH, partial)
            np.testing.assert_array_equal(raw._parse(data, MONTH)[0], [0, 4])
            self.assertEqual(log[0]["slot"], 1)
            self.assertEqual(log[0]["duration_ms"], 60000)
            self.assertEqual(log[0]["following_open_ms"], first + 4 * 300000)
            with self.assertRaises(ValueError):
                hold._complete(SYMBOL, MONTH, partial + b"\n")
            with self.assertRaises(ValueError):
                raw._parse(hold._complete("OLDUSDT", MONTH, partial)[0], MONTH)
        for rows in (
            line(0) + line(1, 60000) + line(2),
            line(0) + line(1, 120000) + line(4),
        ):
            with (
                patch.dict(hold._PARTIALS, {key: (raw._digest(rows), clock)}),
                self.assertRaises(ValueError),
            ):
                hold._complete(SYMBOL, MONTH, rows)

    def test_march_exclusion_is_clock_specific_and_bound_to_the_entire_capture(self):
        opened = int(datetime(2023, 3, 24, 12, 35, tzinfo=UTC).timestamp()) * 1000
        resume = int(datetime(2023, 3, 24, 14, tzinfo=UTC).timestamp()) * 1000

        def line(at, span=300000):
            return f"{at},1,1,1,1,0,{at + span - 1},0,0,0,0,0\n".encode()

        before = line(opened - 300000)
        after = line(resume)
        partial = before + line(opened, 279954) + after
        full, log = hold._complete(SYMBOL, "2023-03", partial)
        self.assertEqual(full, before + after)
        self.assertEqual(log[0]["slot"], 6775)
        self.assertEqual(log[0]["following_open_ms"], resume)
        self.assertEqual(log[0]["duration_ms"], 279954)
        observed = {
            SYMBOL: {"csv_sha256": raw._digest(partial), "excluded_partial": log}
        }
        payload = {
            SYMBOL: [raw._digest(partial), 6775, opened, opened + 279953, resume]
        }
        pin = hashlib.sha256(
            json.dumps(payload, separators=(",", ":")).encode()
        ).hexdigest()
        with self.assertRaises(ValueError):
            hold._check_march("2023-03", observed)
        with patch.object(hold, "_MARCH_CLOCK_SHA", pin):
            hold._check_march("2023-03", observed)
            log[0]["close_ms"] += 1
            with self.assertRaises(ValueError):
                hold._check_march("2023-03", observed)
            with self.assertRaises(ValueError):
                hold._check_march("2023-03", {})
        regular = before + line(opened) + after
        self.assertEqual(hold._complete(SYMBOL, "2023-03", regular), (regular, []))
        for bad in (
            before + line(opened, 279954) + line(resume + 300000),
            line(opened - 600000) + line(opened, 279954) + after,
            line(opened - 300000, 279954) + after,
        ):
            with self.assertRaises(ValueError):
                raw._parse(hold._complete(SYMBOL, "2023-03", bad)[0], "2023-03")

    def test_four_workers_share_one_gate_and_one_cumulative_counter(self):
        job = hold._Job(self.root)
        with (
            patch.object(hold.time, "monotonic", return_value=500.0),
            patch.object(hold.time, "sleep") as delay,
            ThreadPoolExecutor(max_workers=4) as pool,
        ):
            list(pool.map(job.permit, [10_000] * 16))
        self.assertEqual(job.charged, 16 * 10_001)
        self.assertEqual(hold._Job(self.root).attempts, 16)
        self.assertEqual(delay.call_count, 16)
        for call in delay.call_args_list[1:]:
            self.assertAlmostEqual(call.args[0], 0.080)

    def test_complete_staged_pair_after_interruption_is_verified_and_reused(self):
        self.folder.mkdir(parents=True)
        for name, data in self.objects.items():
            (self.folder / (name + ".part")).write_bytes(data)
        self.assertTrue(hold.collect(self.root)["ok"])
        self.assertTrue(hold.verify(self.root)["ok"])
        self.request.assert_not_called()
        self.assertFalse(list(self.folder.glob("*.part")))

    def test_offline_verification_sparse_iterator_and_idempotent_collection(self):
        first = hold.collect(self.root, workers=1)
        self.assertEqual(self.calls, [NAME + ".CHECKSUM", NAME])
        self.assertTrue(first["ok"])
        self.assertEqual(first["gap_rows"], 8350)
        source = (self.dest / "source.json").read_bytes()
        self.assertEqual(first["source_sha256"], hashlib.sha256(source).hexdigest())
        report = json.loads(source)
        self.assertEqual(report["months"][MONTH]["files"][SYMBOL]["gaps"], [[1, 8351]])
        doc = json.loads((self.folder / "download.json").read_bytes())
        self.assertEqual(
            doc["files"][SYMBOL], hashlib.sha256(self.objects[NAME]).hexdigest()
        )
        self.request.reset_mock()
        archive = hold.Archive(self.root, source_sha256=first["source_sha256"])
        self.assertEqual(archive.names, (SYMBOL, "OLDUSDT"))
        self.assertEqual(list(archive.items(MONTH, "OLDUSDT")), [])
        for reader in [archive.items(MONTH), hold.items(self.root, MONTH, [SYMBOL])]:
            [(symbol, slots, values)] = reader
            self.assertEqual(symbol, SYMBOL)
            self.assertEqual(slots.dtype, np.int64)
            np.testing.assert_array_equal(slots, [0, 8351])
            self.assertEqual(values.dtype, np.float64)
            np.testing.assert_array_equal(values, [[1, 3, 1, 2, 4, 8, 2, 2, 4]] * 2)
        for bad in ("../BTCUSDT", "NEWUSDT"):
            with self.assertRaises(ValueError):
                list(archive.items(MONTH, bad))
        with self.assertRaises(ValueError):
            list(archive.items("2024-06"))
        with self.assertRaises(ValueError):
            hold.Archive(self.root, source_sha256="0" * 64)
        for result in (hold.verify(self.root), hold.collect(self.root, workers=2)):
            self.assertEqual(result["source_sha256"], first["source_sha256"])
        self.request.assert_not_called()
        self.assertEqual((self.dest / "source.json").read_bytes(), source)

    def test_interrupted_pair_resumes_only_missing_zip_and_counts_previous_attempts(
        self,
    ):
        def stop(connection, method, path):
            self.send(connection, method, path)
            if path.endswith(".zip"):
                raise raw.AccessStopped("interrupted")

        self.request.side_effect = stop
        with self.assertRaises(raw.AccessStopped):
            hold.collect(self.root, workers=1)
        self.assertTrue((self.folder / (NAME + ".CHECKSUM")).is_file())
        self.assertFalse((self.folder / NAME).exists())
        self.assertFalse((self.folder / "download.json").exists())
        self.assertFalse((self.dest / "source.json").exists())
        (self.folder / (NAME + ".part")).write_bytes(b"partial")
        self.request.side_effect = self.send
        result = hold.collect(self.root, workers=2)
        self.assertEqual(self.calls, [NAME + ".CHECKSUM", NAME, NAME])
        self.assertEqual(result["attempts"], 3)
        self.assertFalse((self.folder / (NAME + ".part")).exists())
        self.assertTrue(hold.verify(self.root)["ok"])

    def test_verified_files_and_manifests_cannot_be_silently_replaced(self):
        hold.collect(self.root)
        self.request.reset_mock()
        for path in [
            self.folder / NAME,
            self.folder / (NAME + ".CHECKSUM"),
            self.folder / "download.json",
            self.dest / "source.json",
        ]:
            data = path.read_bytes()
            path.write_bytes(data[:-1] + b"!")
            with self.subTest(path=path), self.assertRaises(ValueError):
                hold.verify(self.root)
            with self.subTest(path=path), self.assertRaises(ValueError):
                hold.collect(self.root)
            path.write_bytes(data)
        (self.folder / "foreign.zip").write_bytes(b"foreign")
        with self.assertRaises(ValueError):
            hold.verify(self.root)
        self.request.assert_not_called()

    def test_missing_pinned_file_is_an_error_offline(self):
        hold.collect(self.root)
        (self.folder / NAME).unlink()
        self.request.reset_mock()
        with self.assertRaises(ValueError):
            hold.verify(self.root)
        with self.assertRaises(ValueError):
            list(hold.items(self.root, MONTH))
        self.request.assert_not_called()

    def test_bad_zip_member_or_duplicate_clock_cannot_publish(self):
        for obj in (pair(member="../bad.csv"), pair(duplicate=True)):
            with self.subTest(), TemporaryDirectory() as d:
                self.objects = obj
                self.set_inventory()
                with (
                    patch.object(hold, "SOURCE_BYTES", sum(map(len, obj.values()))),
                    self.assertRaises(ValueError),
                ):
                    hold.collect(Path(d))
                self.assertFalse((Path(d) / "holdout13/source.json").exists())

    def test_wrong_sha_and_wrong_length_stop(self):
        for bad in (self.objects[NAME][:-1], b"x" + self.objects[NAME][1:]):
            with (
                self.subTest(),
                TemporaryDirectory() as d,
                patch.dict(self.objects, {NAME: bad}),
                self.assertRaises(ValueError),
            ):
                hold.collect(Path(d), workers=1)

    def test_access_denial_cancels_without_retry(self):
        for status in (403, 418, 429):
            self.status = status
            self.calls.clear()
            with self.subTest(status=status), TemporaryDirectory() as d:
                with self.assertRaises(raw.AccessStopped):
                    hold.collect(Path(d))
                self.assertEqual(self.calls, [NAME + ".CHECKSUM"])
                self.assertFalse((Path(d) / "holdout13/source.json").exists())

    def test_automatic_retry_is_charged_and_paced(self):
        def transient(connection, method, path):
            self.send(connection, method, path)
            if len(self.calls) == 1:
                raise OSError("transient")

        self.request.side_effect = transient
        with (
            patch.object(hold.time, "monotonic", return_value=500.0),
            patch.object(hold.time, "sleep") as delay,
        ):
            result = hold.collect(self.root)
        self.assertEqual(result["attempts"], 3)
        self.assertGreaterEqual(result["charged_bytes"], 3 * 4096)
        self.assertGreaterEqual(
            sum(abs(c.args[0] - 0.080) < 1e-8 for c in delay.call_args_list), 2
        )

    def test_total_ceiling_survives_retry_and_restart(self):
        with patch.object(hold, "NETWORK", 8192):
            self.request.side_effect = OSError("disconnect")
            with self.assertRaises(raw.AccessStopped):
                hold.collect(self.root, workers=1)
            self.assertEqual(self.request.call_count, 2)
            self.request.reset_mock()
            with self.assertRaises(raw.AccessStopped):
                hold.collect(self.root, workers=1)
            self.request.assert_not_called()

    def test_disk_reserve_workers_and_empty_verify_are_local(self):
        for workers in (0, 5):
            with self.assertRaises(ValueError):
                hold.collect(self.root, workers=workers)
        with patch.object(raw.shutil, "disk_usage") as disk:
            disk.return_value.free = raw.RESERVE
            with self.assertRaises(raw.AccessStopped):
                hold.collect(self.root)
        with self.assertRaises(ValueError):
            hold.verify(self.root)
        self.request.assert_not_called()
        self.assertFalse(self.dest.exists())

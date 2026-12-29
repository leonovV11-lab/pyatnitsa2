"""Fully synthetic G fixtures, including HTTPS retries and interrupted writes."""

from __future__ import annotations

import hashlib
import http.client
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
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


def pair(symbol=SYMBOL, *, member=None, duplicate=False):
    name = f"{symbol}-5m-{MONTH}.zip"
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        lines = []
        for slot in (0, 0 if duplicate else 8351):
            at = 1706745600000 + slot * 300000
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

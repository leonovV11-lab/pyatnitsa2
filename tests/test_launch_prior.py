"""Synthetic cases for the bounded earlier archive reader."""

from __future__ import annotations

import hashlib
import unittest
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch
from zipfile import ZipFile

import numpy as np

import research_launch_data as raw
import research_launch_prior as prior
from research_launch_panel import STEP


class EarlierClockTests(unittest.TestCase):
    def test_holdout_clock_is_separate_from_main_acquisition(self):
        for y, m, days in (
            (2023, 11, 30),
            (2023, 12, 31),
            (2024, 1, 31),
            (2024, 2, 29),
            (2024, 3, 31),
            (2024, 4, 30),
            (2024, 5, 31),
        ):
            month = f"{y}-{m:02}"
            first = int(datetime(y, m, 1, tzinfo=UTC).timestamp())
            self.assertEqual(raw._calendar(month), (first, days * 288))
            with self.assertRaises(ValueError):
                raw._months(month, month)

    def test_calendar_is_decode_only(self):
        for m, days in ((6, 30), (7, 31), (8, 31)):
            month = f"2024-{m:02}"
            first = int(datetime(2024, m, 1, tzinfo=UTC).timestamp())
            self.assertEqual(raw._calendar(month), (first, 288 * days))
            self.assertNotIn(month, raw.MONTHS)
            with self.assertRaises(ValueError):
                raw._months(month, month)
            start = first * 1000
            line = f"{start},1,3,1,2,4,{start + 299999},8,2,2,4,0\n".encode()
            slots, values = raw._parse(line, month)
            self.assertEqual(slots.tolist(), [0])
            self.assertEqual(values.shape, (1, 9))
        self.assertEqual(raw.MONTHS[0], "2024-09")
        self.assertEqual(raw._calendar("2026-12")[1], 31 * 288)
        for month in ("2023-10", "2024-6", "2027-01"):
            with self.assertRaises(ValueError):
                raw._calendar(month)


class SourceTests(unittest.TestCase):
    def sample(self, member="BTCUSDT-5m-2024-06.csv", time=1717200000000):
        buf = BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr(member, f"{time},1,3,1,2,4,{time + 299999},8,2,2,4,0\n")
        data = buf.getvalue()
        name = "BTCUSDT-5m-2024-06.zip"
        manifest = f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode()
        inv = {
            "BTCUSDT": ("", {name: len(data), name + ".CHECKSUM": len(manifest)}),
            "ETHUSDT": ("", {}),
        }
        return inv, manifest, data

    def test_paired_inventory_and_unavailable_members(self):
        inv, manifest, data = self.sample()
        items = prior.members(inv, "2024-06")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].symbol, "BTCUSDT")
        self.assertEqual(items[0].size, len(manifest) + len(data))
        files = inv["BTCUSDT"][1]
        for key in list(files):
            with self.assertRaises(ValueError):
                prior.members({"BTCUSDT": ("", {key: files[key]})}, "2024-06")
        with self.assertRaises(ValueError):
            prior.members(inv, "2024-09")

    def test_memory_only_fetch_order_hash_and_rows(self):
        inv, manifest, data = self.sample()
        source = Mock()
        source.request.side_effect = [manifest, data]
        item = prior.members(inv, "2024-06")[0]
        slots, bars, proof = prior.decode(source, item)
        self.assertEqual(slots.tolist(), [0])
        self.assertEqual(bars[0].tolist(), [1, 3, 1, 2, 4, 8, 2, 2, 4])
        self.assertEqual(proof["sha256"], hashlib.sha256(data).hexdigest())
        url = "/data.binance.vision/data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-5m-2024-06.zip"
        self.assertEqual(
            [c.args for c in source.request.call_args_list],
            [(url + ".CHECKSUM", len(manifest)), (url, len(data))],
        )

    def test_wrong_clock_member_size_and_checksum_are_fatal(self):
        for inv, manifest, data in [
            self.sample("../foreign.csv"),
            self.sample(time=1717100000000),
        ]:
            with self.assertRaises(ValueError):
                prior.decode(
                    Mock(request=Mock(side_effect=[manifest, data])),
                    prior.members(inv, "2024-06")[0],
                )
        inv, manifest, data = self.sample()
        for c, z in [
            (manifest, data[:-1]),
            (manifest + b"x", data),
            (b"0" * 64 + manifest[64:], data),
            (manifest, b"x" + data[1:]),
        ]:
            with self.assertRaises(ValueError):
                prior.decode(
                    Mock(request=Mock(side_effect=[c, z])),
                    prior.members(inv, "2024-06")[0],
                )

    def test_global_budget_covers_retries(self):
        job = prior.Job(Path("."))
        with (
            patch.object(prior.time, "sleep") as sleep,
            patch.object(prior.time, "monotonic", return_value=300.0),
        ):
            job.permit(100)
            job.permit(200)
            self.assertGreaterEqual(sleep.call_args.args[0], 0.05499)
            with self.assertRaises(raw.AccessStopped):
                job.permit(prior.NETWORK)
        self.assertTrue(job.client.stop.is_set())

    def test_transport_retry_and_rate_limit_are_both_metered(self):
        job = prior.Job(Path("."))
        response = Mock(status=200, length=0)
        response.read.return_value = b"zip"
        reply = MagicMock()
        reply.__enter__.return_value = response
        with (
            patch.object(prior.time, "sleep"),
            patch.object(
                prior.http.client.HTTPSConnection,
                "request",
                side_effect=[OSError("disconnect"), None, None],
            ),
            patch.object(
                prior.http.client.HTTPSConnection, "getresponse", return_value=reply
            ),
        ):
            self.assertEqual(job.request("/data.binance.vision/sample", 3), b"zip")
            self.assertEqual(job.attempts, 2)
            self.assertEqual(job.charged, 8)
            response.status = 429
            with self.assertRaises(raw.AccessStopped):
                job.request("/data.binance.vision/sample", 3)
            self.assertTrue(job.client.stop.is_set())
            self.assertEqual(job.attempts, 3)


class SliceTests(unittest.TestCase):
    def test_future_crosses_week_into_realigned_identifiers(self):
        entry = prior.WEEK - STEP
        marks = {"ids": np.array([7]), "marks": np.ones((prior.WEEK, 1))}
        later = {"ids": np.array([2, 7]), "marks": np.full((prior.WEEK, 2), 2.0)}
        later["marks"][:, 0] = 3.0
        future = {
            "asset": np.array([7]),
            "tick": np.array([entry]),
            "bars": np.ones((1, 300, 9)),
        }
        future["bars"][0, STEP:, 3] = 2.0
        prior.check_closes(future, marks, later)
        future["bars"][0, STEP, 3] = 1.0
        with self.assertRaises(AssertionError):
            prior.check_closes(future, marks, later)
        later["ids"][1] = 8
        future["bars"][0, STEP:, 3] = np.nan
        prior.check_closes(future, marks, later)

    def test_two_month_window_by_asset_and_clock(self):
        first = prior.Block(100, ("A", "B"), np.ones((5, 2, 9)))
        second = prior.Block(105, ("B", "D"), np.full((4, 2, 9), 3.0))
        ids, x = prior.window(("A", "B", "C", "D"), [first, second], 103, 5)
        np.testing.assert_equal(ids, [0, 1, 3])
        np.testing.assert_equal(
            x[:, :, 3],
            [
                [1, 1, np.nan],
                [1, 1, np.nan],
                [np.nan, 3, 3],
                [np.nan, 3, 3],
                [np.nan, 3, 3],
            ],
        )
        retained = first.suffix(103)
        self.assertEqual(retained.first, 103)
        self.assertEqual(len(retained.grid), 2)
        self.assertFalse(np.shares_memory(retained.grid, first.grid))
        with self.assertRaises(ValueError):
            prior.window(("A", "B", "C", "D"), [first, second], 103, 7)
        with self.assertRaises(ValueError):
            prior.window(("A", "B", "C", "D"), [retained], 102, 1)

    def test_sparse_extract_uses_only_features_and_exact_bar_indices(self):
        ids = np.array([2, 7, 9, 13, 16, 22, 33], np.int32)
        x = np.arange(prior.LENGTH * len(ids) * 9, dtype=float).reshape(
            prior.LENGTH, len(ids), 9
        )
        ticks = np.array([0, 0, 0, 0, 0, 0, prior.WEEK - STEP], np.int16)
        f = np.zeros((len(ids), len(prior.COLUMNS)))
        for j, (key, good, bad) in enumerate(
            (
                ("r4h", -0.02, -0.01999),
                ("residual_4h", -0.02, 0),
                ("r15m", 0.001, 0),
                ("flow_change", 0.001, 0),
                ("r1h", 0.01, 0.011),
            ),
            1,
        ):
            i = prior.COLUMNS.index(key)
            f[:, i] = good
            f[j, i] = bad
        data = {
            "features": f,
            "tick": ticks,
            "asset": ids,
            "eligible": np.zeros(len(ids), bool),
        }
        out = prior.sparse(data, ids, x)
        np.testing.assert_array_equal(out["tick"], [0, prior.WEEK - STEP])
        np.testing.assert_array_equal(out["asset"], [2, 33])
        self.assertEqual(out["bars"].shape, (2, 300, 9))
        np.testing.assert_array_equal(
            out["bars"][0], x[prior.WEEK : prior.WEEK + 300, 0]
        )
        np.testing.assert_array_equal(out["bars"][1], x[-300:, 6])
        f[:] = 0
        self.assertEqual(prior.sparse(data, ids, x)["bars"].shape, (0, 300, 9))

    def test_storage_reserve_rejects_writes_before_using_space(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(prior.shutil, "disk_usage") as usage,
        ):
            folder = Path(tmp)
            usage.return_value.free = 950_000_500
            with self.assertRaises(raw.AccessStopped):
                prior.space(folder, 1000)
            usage.return_value.free = 5_000_000_000
            with self.assertRaises(raw.AccessStopped):
                prior.space(folder, 130_000_001)
            self.assertEqual(list(folder.iterdir()), [])

    def test_process_all_intervals_no_zip_or_repeat_admission(self):
        names = ("BTCUSDT",)
        scheduled = {m: [prior.Target("BTCUSDT", m, 100, 90)] for m in prior.MONTHS}
        facts = {
            "source_bytes": 570,
            "archives": {m: 1 for m in prior.MONTHS},
            "catalog_sha256": "demo",
        }
        source = names, scheduled, facts
        calls = []

        def synthetic(job, pool, month, items):
            calls.append(month)
            first, bars = raw._calendar(month)
            grid = np.empty((bars, 1, 9))
            grid[:] = [1, 1.1, 0.9, 1, 10000, 10000, 100, 5000, 5000]
            return prior.Block(first // 300, names, grid), {
                "BTCUSDT": {
                    "sha256": "a" * 64,
                    "checksum_sha256": "b" * 64,
                    "rows": bars,
                    "repeated": 0,
                }
            }

        with (
            TemporaryDirectory() as tmp,
            patch.object(prior, "plan", return_value=source),
            patch.object(prior, "month_grid", side_effect=synthetic),
            patch.object(prior, "audit_week", return_value={"ok": True}) as audit,
            patch.object(
                prior.Job, "request", side_effect=AssertionError("unexpected network")
            ),
            patch.object(prior.shutil, "disk_usage") as usage,
        ):
            usage.return_value.free = 5_000_000_000
            v = Path(tmp)
            with patch.object(prior, "space", wraps=prior.space) as check:
                built = prior.build(v, workers=1)
            self.assertTrue(
                all(c.args[0] == v / "prior11" for c in check.call_args_list)
            )
            self.assertEqual(calls, list(prior.MONTHS))
            self.assertEqual(audit.call_count, 11)
            self.assertEqual(prior.verify(v), built)
            output = v / "prior11"
            self.assertFalse(list(output.rglob("*.zip")))
            self.assertEqual(len(list((output / "future").glob("*.npz"))), 11)
            with np.load(output / "future" / "week_-19.npz") as future:
                self.assertEqual(future["bars"].shape, (0, 300, 9))
            with self.assertRaises(ValueError):
                prior.build(v, workers=1)
            self.assertEqual(calls, list(prior.MONTHS))
            (output / "future" / "week_-19.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                prior.verify(v)

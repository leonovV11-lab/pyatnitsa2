import hashlib
import json
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import quote
from zipfile import ZipFile

import research_launch_data as launch
import research_launch_minutes as audit


def archive(name, rows, member=None):
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr(member or name[:-3] + "csv", "\n".join(rows) + "\n")
    data = buf.getvalue()
    return {
        name: data,
        name + ".CHECKSUM": f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode(),
    }


def candle(month, minute, width=1, short=False):
    scale = 1000 if month < "2025-01" else 1_000_000
    start = (launch._calendar(month)[0] + minute * 60) * scale
    end = start + width * 60 * scale - (1000 if short else 1)
    return (
        f"{start},1,3,1,2,{4 * width},{end},"
        f"{8 * width},{2 * width},{2 * width},{4 * width},0"
    )


class LaunchMinutesTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory()))
        self.raw, self.cache = base / "raw", base / "minutes"
        self.inventory = {}
        self.remote = {}
        self.requests = []
        self.enterContext(
            patch.object(launch, "_inventory", return_value=(self.inventory, "pin"))
        )
        self.enterContext(
            patch.object(
                launch.PublicFiles, "request", autospec=True, side_effect=self.request
            )
        )
        self.enterContext(patch.object(launch.time, "sleep"))
        self.enterContext(patch.object(launch, "_space"))

    def request(self, client, path, limit):
        self.assertEqual(client.host, "s3-ap-northeast-1.amazonaws.com")
        self.requests.append(path)
        data = self.remote[path]
        self.assertLessEqual(len(data), limit)
        return data

    def install(self, month="2025-02", series=None):
        folder = self.raw / month
        folder.mkdir(parents=True)
        pins = {}
        for symbol, bars in (
            series or {"BTCUSDT": [(0, False)], "ETHUSDT": [(0, False)]}
        ).items():
            name = f"{symbol}-5m-{month}.zip"
            files = archive(name, [candle(month, k * 5, 5, short) for k, short in bars])
            self.inventory.setdefault(symbol, ("", {}))[1].update(
                {k: len(v) for k, v in files.items()}
            )
            pins[symbol] = hashlib.sha256(files[name]).hexdigest()
            for key, data in files.items():
                (folder / key).write_bytes(data)
            for day in {k // 288 for k, _ in bars}:
                self.minutes(
                    symbol,
                    f"{month}-{day + 1:02}",
                    [
                        candle(month, k * 5 + j, short=short and j == 4)
                        for k, short in bars
                        if k // 288 == day
                        for j in range(5)
                    ],
                )
        (folder / "download.json").write_text(
            json.dumps({"month": month, "catalog_sha256": "pin", "files": pins})
        )
        report = launch._verify_month(self.raw, month, self.inventory, "pin")
        self.assertTrue(report["ok"])
        verify = folder / "verification.json"
        verify.write_text(json.dumps(report))
        return verify

    def minutes(self, symbol, day, rows, member=None):
        name = f"{symbol}-1m-{day}.zip"
        for key, data in archive(name, rows, member).items():
            url = quote(
                f"/data.binance.vision/data/spot/daily/klines/{symbol}/1m/{key}"
            )
            self.remote[url] = data

    def run_cli(self, month="2025-02", fetch=True, code=0):
        args = [str(self.raw), str(self.cache), "--start", month, "--end", month]
        out = StringIO()
        with redirect_stdout(out):
            result = audit.main(args + (["--fetch"] if fetch else []))
        self.assertEqual(result, code, out.getvalue())
        self.assertEqual(json.loads(out.getvalue())["ok"], code == 0)
        return out.getvalue()

    def test_all_terminal_days_once_and_two_other_controls_with_replay(self):
        self.install(
            series={
                "AMBUSDT": [(0, True), (2, True), (293, True)],
                "BTCUSDT": [(0, False), (14 * 288 + 2, False)],
                "ETHUSDT": [(2, False)],
                "SOLUSDT": [(2, False)],
            }
        )
        self.run_cli(fetch=False, code=1)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.requests)
        fetched = self.run_cli()
        report = json.loads(fetched)
        control = min(
            ("ETHUSDT", "SOLUSDT"),
            key=lambda s: hashlib.sha256((s + "2025-02").encode()).digest(),
        )
        self.assertEqual(
            [(x["symbol"], x["date"]) for x in report["days"]],
            [
                ("AMBUSDT", "2025-02-01"),
                ("AMBUSDT", "2025-02-02"),
                ("BTCUSDT", "2025-02-15"),
                (control, "2025-02-01"),
            ],
        )
        self.assertEqual(report["archives_5m"], 3)
        self.assertEqual(report["bars_compared"], 5)
        self.assertEqual(report["bars_matched"], 5)
        self.assertEqual(report["missing_both"], 4 * 288 - 5)
        self.assertEqual(report["terminal_rows"], 3)
        self.assertEqual(report["terminal_matched"], 3)
        self.assertEqual(len(self.requests), 8)
        self.requests.clear()
        self.assertEqual(fetched, self.run_cli(fetch=False))
        self.assertEqual(fetched, self.run_cli())
        self.assertFalse(self.requests)

    def test_archives_from_disjoint_months_share_cache_legacy_units_and_unicode(self):
        verify = self.install("2024-09")
        doc = json.loads(verify.read_bytes())
        for file in doc["files"].values():
            del file["terminal_ms_close"]
        verify.write_text(json.dumps(doc))
        self.install("2026-11", {"BTCUSDT": [(0, False)], "币安人生USDT": [(3, False)]})
        result = self.run_cli("2024-09")
        self.run_cli("2026-11")
        self.assertEqual(len(self.requests), 8)
        self.assertEqual(self.run_cli("2024-09", fetch=False), result)

    def test_short_5m_may_correspond_to_normal_precision_last_minute(self):
        self.install(
            series={
                "ABCUSDT": [(0, True)],
                "BTCUSDT": [(0, False)],
                "ETHUSDT": [(0, False)],
            }
        )
        self.minutes("ABCUSDT", "2025-02-01", [candle("2025-02", k) for k in range(5)])
        report = json.loads(self.run_cli())
        self.assertEqual(report["terminal_matched"], 1)
        self.assertEqual(report["days"][0]["minute_ms_close"], [])

    def test_missing_partial_and_extra_5m_slots_are_not_silently_dropped(self):
        self.install(
            series={"BTCUSDT": [(0, False), (1, False)], "ETHUSDT": [(0, False)]}
        )
        self.minutes(
            "BTCUSDT",
            "2025-02-01",
            [candle("2025-02", j) for j in [0, 1, 2, 4, *range(10, 15)]],
        )
        report = json.loads(self.run_cli(code=1))
        self.assertEqual(report["bars_compared"], 1)
        self.assertEqual(report["mismatch_bars"], 3)
        self.assertEqual([m["bar"] for m in report["days"][0]["mismatches"]], [0, 1, 2])

    def test_all_nine_fields_and_single_quote_atom_count(self):
        self.install()
        rows = [
            candle("2025-02", k)
            .replace(",1,3,1,2,4,", ",2,4,0.5,3,5,")
            .replace(",8,2,2,4,0", ",8.00000001,3,3,5,0")
            for k in range(5)
        ]
        self.minutes("BTCUSDT", "2025-02-01", rows)
        report = json.loads(self.run_cli(code=1))
        self.assertEqual(
            report["days"][0]["mismatches"][0]["fields"], list(launch.FIELDS)
        )
        self.assertEqual(report["bars_matched"], 1)

    def test_minutes_without_trades_do_not_change_ohlc(self):
        self.install()
        rows = [candle("2025-02", k) for k in range(5)]
        rows[0] = (
            rows[0]
            .replace(",1,3,1,2,4,", ",9,9,9,9,0,")
            .replace(",8,2,2,4,0", ",0,0,0,0,0")
        )
        rows[1] = (
            rows[1]
            .replace(",1,3,1,2,4,", ",1,3,1,2,8,")
            .replace(",8,2,2,4,0", ",16,4,4,8,0")
        )
        self.minutes("BTCUSDT", "2025-02-01", rows)
        self.run_cli()

    def test_clocks_precision_order_and_bad_flow_rejected(self):
        self.install()
        rows = [candle("2025-02", k) for k in range(5)]
        for invalid in (
            [],
            [rows[1], rows[0]],
            [rows[0], rows[0]],
            [candle("2025-02", 1440)],
            [candle("2024-09", 0)],
            [candle("2025-02", 0, short=True)],
            [rows[0].replace(",8,2,2,4,0", ",8.000000001,2,2,4,0")],
            [rows[0].replace(",8,2,2,4,0", ",8,2,5,4,0")],
            [rows[0].replace(",8,2,2,4,0", ",8,2.5,2,4,0")],
            [rows[0].replace(",8,2,2,4,0", ",8,2,2,0.00000001,0")],
        ):
            with self.subTest(invalid=invalid):
                self.minutes("BTCUSDT", "2025-02-01", invalid)
                self.assertIn(
                    "BTCUSDT-1m-2025-02-01.zip",
                    json.loads(self.run_cli(code=1))["error"],
                )

    def test_short_minute_followed_by_immediate_trading_is_invalid(self):
        self.install(
            series={
                "ABCUSDT": [(0, True)],
                "BTCUSDT": [(0, False)],
                "ETHUSDT": [(0, False)],
            }
        )
        self.minutes(
            "ABCUSDT",
            "2025-02-01",
            [candle("2025-02", k, short=k == 4) for k in range(6)],
        )
        self.assertIn("without a gap", json.loads(self.run_cli(code=1))["error"])
        self.assertFalse(list(self.cache.glob("*")))

    def test_btc_terminal_does_not_double_as_a_control(self):
        self.install(
            series={
                "BTCUSDT": [(0, True)],
                "SOLUSDT": [(0, False)],
                "ETHUSDT": [(0, False)],
            }
        )
        report = json.loads(self.run_cli())
        self.assertEqual(report["archives_1m"], 3)
        self.assertEqual(report["control_archives"], 2)
        self.assertEqual(report["terminal_matched"], 1)

    def test_wrong_5m_row_count_fails_before_fetch(self):
        verify = self.install()
        doc = json.loads(verify.read_bytes())
        doc["files"]["ETHUSDT"]["rows"] += 1
        verify.write_text(json.dumps(doc))
        self.run_cli(code=1)
        self.assertFalse(self.requests)

    def test_corrupt_month_terminal_pin_and_bounds_fail_before_requests(self):
        verify = self.install()
        doc = json.loads(verify.read_bytes())
        self.run_cli("2024-08", code=1)
        for change in ({"ok": False}, {"month": "2025-03"}, {"download_sha256": "new"}):
            verify.write_text(json.dumps(doc | change))
            self.run_cli(code=1)
        for mark in ([0], [-1], [True], [0, 0], [288 * 28]):
            doc["files"]["BTCUSDT"]["terminal_ms_close"] = mark
            verify.write_text(json.dumps(doc))
            self.run_cli(code=1)
        self.assertFalse(self.requests)

    def test_checksum_member_and_cache_budget_fail_closed(self):
        self.install()
        key = next(k for k in self.remote if k.endswith(".CHECKSUM"))
        manifest = self.remote[key]
        self.remote[key] = b"0" * 64 + manifest[64:]
        self.run_cli(code=1)
        self.remote[key] = manifest
        self.minutes("BTCUSDT", "2025-02-01", ["malformed"], "../other.csv")
        self.run_cli(code=1)
        self.assertFalse(list(self.cache.glob("*")))
        self.minutes("BTCUSDT", "2025-02-01", [candle("2025-02", k) for k in range(5)])
        with patch.object(audit, "DAY_CSV", 100):
            self.run_cli(code=1)
        with patch.object(audit, "MAX_CACHE", 100):
            self.run_cli(code=1)
        self.assertFalse(list(self.cache.glob("*")))
        self.run_cli()
        with patch.object(audit, "MAX_CACHE", 100):
            self.run_cli(fetch=False, code=1)
        next(self.cache.glob("*.zip")).write_bytes(b"changed")
        self.requests.clear()
        self.run_cli(code=1)
        self.assertFalse(self.requests)

    def test_reject_overlapping_or_unrelated_cache_and_excessive_plan(self):
        self.install()
        with patch.object(audit, "MAX_DAYS", 1):
            self.run_cli(code=1)
        self.cache.mkdir(exist_ok=True)
        (self.cache / "unrelated").write_text("keep")
        self.run_cli(code=1)
        self.cache = self.raw / "cache"
        self.run_cli(code=1)
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.requests)

    def test_cache_rejects_hard_links(self):
        self.install()
        self.cache.mkdir()
        original = self.cache.parent / "original"
        original.write_bytes(b"keep")
        (self.cache / "BTCUSDT-1m-2025-02-01.zip").hardlink_to(original)
        self.run_cli(code=1)
        self.assertFalse(self.requests)
        self.assertEqual(original.read_bytes(), b"keep")

    def test_all_idle_and_exact_small_fractions(self):
        rows = [
            candle("2025-02", k)
            .replace(",1,3,1,2,4,", ",1.12345678,1.12345678,1.12345678,1.12345678,0,")
            .replace(",8,2,2,4,0", ",0,0,0,0,0")
            .encode()
            for k in range(5)
        ]
        minutes, _ = audit._table(rows, "2025-02-01", 1, [])
        self.assertEqual(
            audit._fold(list(minutes.values())), (112345678,) * 4 + (0,) * 5
        )

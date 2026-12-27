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

PARTIAL_5M = (
    "1793675100000000,0.02595000,0.02608000,0.02595000,0.02602000,12974.70000000,"
    "1793675174476438,338.07564900,9,11529.50000000,300.55036500,0"
)
PARTIAL_1M = [
    (
        "1793675100000000,0.02595000,0.02608000,0.02595000,0.02608000,12655.50000000,"
        "1793675159999999,329.77006500,8,11529.50000000,300.55036500,0"
    ),
    (
        "1793675160000000,0.02602000,0.02602000,0.02602000,0.02602000,319.20000000,"
        "1793675174476438,8.30558400,1,0.00000000,0.00000000,0"
    ),
]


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

    def install(self, month="2025-02", series=None, duplicates=None, tail=None):
        folder = self.raw / month
        folder.mkdir(parents=True)
        pins = {}
        for symbol, bars in (
            series or {"BTCUSDT": [(0, False)], "ETHUSDT": [(0, False)]}
        ).items():
            name = f"{symbol}-5m-{month}.zip"
            rows = [candle(month, k * 5, 5, short) for k, short in bars]
            if symbol == "VELODROMEUSDT" and tail:
                rows.append(tail)
                pin = hashlib.sha256(("\n".join(rows) + "\n").encode()).hexdigest()
                self.enterContext(patch.object(launch, "INCOMPLETE_NOVEMBER", pin))
            repeated = (duplicates or {}).get(symbol, [])
            if repeated:
                after = max(repeated) + 1
                rows[after:after] = [rows[k] for k in repeated]
            files = archive(name, rows)
            self.inventory.setdefault(symbol, ("", {}))[1].update(
                {k: len(v) for k, v in files.items()}
            )
            pins[symbol] = hashlib.sha256(files[name]).hexdigest()
            for key, data in files.items():
                (folder / key).write_bytes(data)
            for day in {k // 288 for k, _ in bars if not repeated or k in repeated}:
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
        self.assertNotIn("duplicate", fetched)
        self.assertNotIn("partial", fetched)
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

    def install_repeated_block(self, marks):
        return self.install(
            "2026-02",
            {
                "BTCUSDT": [(0, False)],
                "ETHUSDT": [(0, False)],
                "SCRTUSDT": [(i, False) for i in range(28 * 288)],
            },
            {"SCRTUSDT": marks},
        )

    def test_repeated_block_adds_one_day_and_counts_each_unique_bar_once(self):
        marks = list(range(2880, 2894))
        self.install_repeated_block(marks)
        result = self.run_cli("2026-02")
        report = json.loads(result)
        self.assertEqual(report["archives_5m"], 3)
        self.assertEqual(report["control_archives"], 2)
        self.assertEqual(report["bars_compared"], 288 + 2)
        self.assertEqual(report["duplicate_rows"], 14)
        self.assertEqual(report["duplicate_matched"], 14)
        day = report["days"][-1]
        self.assertEqual(day["date"], "2026-02-11")
        self.assertEqual(day["duplicates"], marks)
        self.assertEqual(day["duplicate_matched"], 14)
        self.assertEqual(day["bars_matched"], 288)
        self.assertEqual(result, self.run_cli("2026-02", fetch=False))

    def test_repeated_block_across_days_and_changed_minute(self):
        self.install_repeated_block([287, 288, 288])
        rows = [candle("2026-02", j) for j in range(1440, 2880)]
        rows[0] = rows[0].replace(",1,3,1,2,4,", ",1,4,1,2,4,")
        self.minutes("SCRTUSDT", "2026-02-02", rows)
        report = json.loads(self.run_cli("2026-02", code=1))
        self.assertEqual(report["archives_1m"], 4)
        self.assertEqual(report["duplicate_rows"], 3)
        self.assertEqual(report["duplicate_matched"], 1)
        self.assertEqual(report["bars_compared"], 2 * 288 + 2)
        self.assertEqual(report["mismatch_bars"], 1)
        self.assertEqual(report["days"][-1]["mismatches"][0]["bar"], 288)

    def test_conflicting_nonidentical_or_reordered_5m_rows_rejected(self):
        lines = [candle("2026-02", j * 5, 5).encode() for j in range(28 * 288)]
        for modified in (
            lines + [lines[0].replace(b",1,3,", b",1,4,")],
            lines + [lines[0].replace(b",1,3,", b",1.0,3,")],
            [lines[1], lines[0], *lines[2:], lines[0]],
            [*lines[:-1], lines[0]],
            [*lines, lines[1]],
        ):
            with self.assertRaises(ValueError):
                audit._calendar_lines(modified, "2026-02", [0])

    def test_unconfirmed_or_malformed_duplicate_marks_rejected_offline(self):
        verify = self.install_repeated_block([287, 288])
        doc = json.loads(verify.read_bytes())
        for marks in ([287], [True], [288, 287], [-1], [28 * 288], "287"):
            doc["files"]["SCRTUSDT"]["duplicates"] = marks
            verify.write_text(json.dumps(doc))
            self.run_cli("2026-02", code=1)
        self.assertFalse(self.requests)

    def install_partial(self, tail=PARTIAL_5M):
        verify = self.install(
            "2026-11",
            {
                "BTCUSDT": [(0, False)],
                "ETHUSDT": [(0, False)],
                "VELODROMEUSDT": [(k, False) for k in range(613)],
            },
            tail=tail,
        )
        rows = [candle("2026-11", k) for k in range(2880, 3065)] + PARTIAL_1M
        self.minutes("VELODROMEUSDT", "2026-11-03", rows)
        return verify, rows

    def test_excluded_partial_checked_separately_after_all_complete_bars(self):
        self.install_partial()
        output = self.run_cli("2026-11")
        report = json.loads(output)
        self.assertEqual(report["archives_1m"], 3)
        self.assertEqual(report["control_archives"], 2)
        self.assertEqual(report["partial_rows"], 1)
        self.assertEqual(report["partial_matched"], 1)
        self.assertEqual(report["bars_matched"], 39)
        day = report["days"][-1]
        self.assertEqual(day["date"], "2026-11-03")
        self.assertEqual(day["excluded_partial"], [613])
        self.assertEqual(day["partial_matched"], 1)
        self.assertEqual(day["minute_rows"], 187)
        self.assertEqual(day["bars_compared"], 37)
        self.assertEqual(day["bars_matched"], 37)
        self.assertEqual(day["missing_both"], 250)
        self.assertEqual(output, self.run_cli("2026-11", fetch=False))

    def test_partial_price_volume_and_trade_errors_do_not_affect_full_bars(self):
        self.install_partial(
            PARTIAL_5M.replace("0.02608000", "0.02609000")
            .replace("12974.70000000", "12974.70000001")
            .replace("338.07564900,9,", "338.07564901,10,")
        )
        report = json.loads(self.run_cli("2026-11", code=1))
        self.assertEqual(report["partial_matched"], 0)
        self.assertEqual(report["bars_matched"], 39)
        self.assertEqual(
            report["days"][-1]["mismatches"],
            [
                {
                    "bar": 613,
                    "fields": ["high", "volume", "quote_volume", "trades"],
                    "minutes": 2,
                }
            ],
        )

    def test_partial_minute_pair_requires_exact_times_and_contents(self):
        _, rows = self.install_partial()
        for modified in (
            rows[:-1],
            rows[1:],
            rows + [candle("2026-11", 3067)],
            [*rows[:-1], candle("2026-11", 3066)],
            [*rows[:-1], rows[-1].replace("74476438", "74476437")],
            [*rows[:-2], rows[-2].replace("59999999", "59999000"), rows[-1]],
            [
                *rows[:-2],
                rows[-2].replace(",8,", ",7,"),
                rows[-1].replace(",1,", ",2,"),
            ],
        ):
            self.minutes("VELODROMEUSDT", "2026-11-03", modified)
            self.run_cli("2026-11", code=1)
        bad_first = rows[0].replace(",1,3,", ",1,4,")
        self.minutes("VELODROMEUSDT", "2026-11-03", [bad_first, *rows[1:]])
        report = json.loads(self.run_cli("2026-11", code=1))
        self.assertEqual(report["partial_matched"], 1)
        self.assertEqual(report["bars_matched"], 38)
        self.assertEqual(report["days"][-1]["mismatches"][0]["bar"], 576)

    def test_partial_marks_are_mandatory_and_pinned_before_fetch(self):
        verify, _ = self.install_partial()
        for marks in (None, [], [612], [613.0], [613, 613], [True], "613"):
            doc = json.loads(verify.read_bytes())
            info = doc["files"]["VELODROMEUSDT"]
            if marks is None:
                del info["excluded_partial"]
            else:
                info["excluded_partial"] = marks
            verify.write_text(json.dumps(doc))
            self.run_cli("2026-11", code=1)
        doc["files"]["VELODROMEUSDT"]["excluded_partial"] = [613]
        doc["files"]["BTCUSDT"]["excluded_partial"] = [613]
        verify.write_text(json.dumps(doc))
        self.run_cli("2026-11", code=1)
        self.assertFalse(self.requests)

    def test_partial_clock_exception_is_scoped_to_one_day_and_symbol(self):
        rows = [candle("2026-11", k * 5, 5).encode() for k in range(576, 613)]
        rows.append(PARTIAL_5M.encode())
        for symbol, date, lines in (
            (None, "2026-11-03", rows),
            ("BTCUSDT", "2026-11-03", rows),
            ("VELODROMEUSDT", "2026-11-04", rows),
            (
                "VELODROMEUSDT",
                "2026-11-03",
                [*rows[:-1], candle("2026-11", 3065, 5).encode()],
            ),
            (
                "VELODROMEUSDT",
                "2026-11-03",
                [*rows[:-1], candle("2026-11", 3070, 5).encode()],
            ),
        ):
            with self.assertRaises(ValueError):
                audit._table(lines, date, 5, [], partial_symbol=symbol)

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

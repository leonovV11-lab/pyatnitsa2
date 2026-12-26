import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal, Inexact, localcontext
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from live_weekly_equity import calculate_weekly_equity, format_weekly_equity, main

START = 1798405200  # 28 December 2026, Monday 00:00 MSK
END = START + 7 * 86400


def history(account_type="virtual", end=END) -> dict:
    source = {"scope": "example", "account_type": account_type}
    snapshot = dict(source, complete=True)
    interval = dict(snapshot, start=START, end=end)
    return dict(
        source, start=START, end=end,
        opening=dict(snapshot, at=START, gross_assets_usdt="120", liabilities_usdt="20"),
        closing=dict(snapshot, at=end, gross_assets_usdt="175", liabilities_usdt="25"),
        external_flows=dict(interval, items=[
            {"id": "in", "at": START, "kind": "deposit", "amount_usdt": "50"},
            {"id": "out", "at": end - 1, "kind": "withdrawal", "amount_usdt": "10"},
        ]),
        linked_pnl=dict(interval, net_usdt="7"),
        model_pnl=dict(interval, net_usdt="-9"),
    )


class WeeklyEquityTests(unittest.TestCase):
    def test_equity_excludes_debt_and_external_flows_and_keeps_comparisons_separate(self):
        for kind in ("actual", "virtual"):
            report = calculate_weekly_equity(history(kind))
            capital = report.capital
            assert capital is not None
            self.assertEqual((capital.opening_usdt, capital.closing_usdt), (100, 150))
            self.assertEqual((capital.deposits_usdt, capital.withdrawals_usdt), (50, 10))
            self.assertEqual((capital.change_usdt, capital.percent_of_opening), (10, 10))
            self.assertEqual((report.linked_pnl_usdt, report.model_pnl_usdt), (7, -9))
            self.assertEqual(report.difference_usdt, 3)
            text = format_weekly_equity(report)
            self.assertIn("28.12.2026 00:00", text)
            self.assertIn("04.01.2027 00:00", text)
            self.assertIn("виртуальный" if kind == "virtual" else "фактический", text)
            self.assertNotIn("example", text)
            self.assertNotIn("подтвержд", text.lower())

    def test_no_transfers_is_explicit_and_money_stays_exact(self):
        data = history(end=START + 600)
        data["external_flows"]["items"] = []
        data["closing"]["gross_assets_usdt"] = "124.99999999999999999999"
        with localcontext() as ctx:
            ctx.prec = 4
            report = calculate_weekly_equity(data)
        assert report.capital is not None
        self.assertEqual(report.capital.change_usdt, Decimal("-0.00000000000000000001"))
        self.assertIn("часть недели", format_weekly_equity(report))

    def test_zero_or_negative_opening_equity_has_no_percentage(self):
        for debt in (120, 121):
            data = history()
            data["opening"]["liabilities_usdt"] = debt
            report = calculate_weekly_equity(data)
            assert report.capital is not None
            self.assertIsNone(report.capital.percent_of_opening)
            self.assertNotIn("%", format_weekly_equity(report))

    def test_repeating_percentage_is_independent_of_caller_decimal_context(self):
        data = history()
        data["opening"].update(gross_assets_usdt=Decimal("23.00"))
        with localcontext() as ctx:
            ctx.traps[Inexact] = True
            report = calculate_weekly_equity(data)
        assert report.capital is not None
        self.assertEqual(report.capital.change_usdt, 107)

    def test_no_substitution_of_budget_linked_or_model_result_for_incomplete_capital(self):
        for section in ("opening", "closing", "external_flows"):
            for change in (None, {"scope": "other"}, {"account_type": "actual"},
                           {"complete": False}, {"complete": 1}):
                with self.subTest(section=section, change=change):
                    data = history()
                    if change is None:
                        del data[section]
                    else:
                        data[section].update(change)
                    report = calculate_weekly_equity(data)
                    self.assertIsNone(report.capital)
                    self.assertIsNone(report.difference_usdt)
                    self.assertEqual((report.linked_pnl_usdt, report.model_pnl_usdt), (7, -9))
                    self.assertIn("недоступ", format_weekly_equity(report))

    def test_must_have_complete_matching_snapshot_and_transfer_period(self):
        for section, key, value in (
            ("opening", "at", START + 1), ("closing", "at", END - 1),
            ("opening", "liabilities_usdt", None), ("closing", "gross_assets_usdt", None),
            ("opening", "gross_assets_usdt", "-1"), ("closing", "liabilities_usdt", "-1"),
            ("external_flows", "start", START - 1), ("external_flows", "end", END - 1),
            ("external_flows", "items", None),
        ):
            with self.subTest(section=section, key=key, value=value):
                data = history()
                if value is None:
                    del data[section][key]
                else:
                    data[section][key] = value
                self.assertIsNone(calculate_weekly_equity(data).capital)

    def test_external_transfer_ids_time_direction_and_amounts_are_strict(self):
        for key, value in (
            ("id", "in"), ("id", " "), ("at", END), ("at", START - 1),
            ("kind", "internal"), ("amount_usdt", 0), ("amount_usdt", "-1"),
            ("amount_usdt", True), ("amount_usdt", 0.1), ("amount_usdt", "NaN"),
            ("amount_usdt", "Infinity"), ("amount_usdt", "1e99999"), ("scope", "other"),
            ("amount_usdt", Decimal("NaN")), ("amount_usdt", Decimal("1E-25")),
        ):
            with self.subTest(key=key, value=value):
                data = history()
                data["external_flows"]["items"][1][key] = value
                self.assertIsNone(calculate_weekly_equity(data).capital)

    def test_only_valid_comparisons_are_shown_and_missing_is_not_zero(self):
        for key, value in (("scope", "other"), ("complete", False), ("start", START + 1),
                           ("end", END - 1), ("net_usdt", "NaN"), ("account_type", "actual")):
            data = history()
            data["linked_pnl"][key] = value
            del data["model_pnl"]
            report = calculate_weekly_equity(data)
            self.assertIsNotNone(report.capital)
            self.assertIsNone(report.linked_pnl_usdt)
            self.assertIsNone(report.model_pnl_usdt)
            self.assertIsNone(report.difference_usdt)
        data = history()
        data["linked_pnl"]["net_usdt"] = 0
        data["model_pnl"]["complete"] = False
        report = calculate_weekly_equity(data)
        self.assertEqual(report.difference_usdt, 10)
        self.assertIsNone(report.model_pnl_usdt)

    def test_invalid_scope_or_moscow_period_rejected(self):
        for key, value in (
            ("start", START - 1), ("start", START + 1), ("start", START + 10800),
            ("end", START), ("end", END + 1), ("end", True), ("start", 10**30),
            ("account_type", "model"), ("scope", ""),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                calculate_weekly_equity(dict(history(), **{key: value}))
        with self.assertRaises(ValueError):
            calculate_weekly_equity(dict(history(), complete=False))

    def test_cli_handles_complete_partial_and_invalid_files_without_echoing_input(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "week.json"
            for raw, expected in (
                (json.dumps(history()), 0), (json.dumps(dict(history(), opening=None)), 1),
                (json.dumps(history()).replace('"25"', '"25", "liabilities_usdt": "0"'), 2),
                ("private", 2), ("[]", 2),
                (json.dumps(history()).replace('"25"', 'NaN'), 2),
                (json.dumps(history()).replace('"25"', '1e9999999999999999999999999'), 2),
                (json.dumps(history()).replace('"25"', '25.5'), 0),
            ):
                path.write_text(raw, encoding="utf-8")
                out, err = StringIO(), StringIO()
                with self.subTest(raw=raw[:12]), redirect_stdout(out), redirect_stderr(err):
                    self.assertEqual(main([str(path)]), expected)
                    self.assertNotIn("private", out.getvalue() + err.getvalue())
                    if expected < 2:
                        self.assertIn("МСК", out.getvalue())
                    else:
                        self.assertTrue(err.getvalue())

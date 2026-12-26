"""Synthetic inputs only. Times are historical UTC seconds, prices and sizes are invented."""

import asyncio
import copy
import json
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import live_market_check
import market
from research_handler_replay import replay

CLOSE = 1_800_000_000
NOW = CLOSE + 60


def book(at, *, bid="99.90", asks=None):
    return {"observed_at": at - 0.1, "available_at": at, "source_at": at - 0.05,
            "bids": [[bid, "3"]], "asks": asks if asks is not None else [["100", "3"]]}


def archive_row():
    return {
        "decision_at": NOW, "setup_at": NOW - 1, "venue": "okx", "kind": "news",
        "news": {"published_at": CLOSE - 800, "available_at": CLOSE - 500},
        "setup": {"symbol": "AAA/USDT", "strategy": "trend_v1", "score": 80, "reference": 100,
                  "atr": 2, "stop": 98, "tp1": 104, "tp2": 108, "eligible": True,
                  "snapshot_5m_close": CLOSE, "event_known_at": CLOSE - 500},
        "fee_rate": "0.001", "spendable": "100.20", "risk": "10", "entry_headroom": False,
        "rules": {"available_at": CLOSE - 10, "tick_size": "0.01", "quantity_step": "0.1",
                  "min_quantity": "0.1"},
        "books": [book(NOW), book(NOW + 1, asks=[["99.95", "0.2"], ["100", "0.3"], ["100.1", "5"]])],
    }


class HandlerReplayTests(unittest.TestCase):
    def run_row(self, row, latency_ms=1000):
        result, = replay([row], latency_ms=latency_ms)
        return result

    def test_unexpected_suspension_aborts_and_restores_real_clock(self):
        async def suspending_price(*args, **kwargs):
            await asyncio.sleep(0)

        clock = market.time
        with (
            patch.object(live_market_check, "refresh_technical_setup", suspending_price),
            self.assertRaisesRegex(RuntimeError, "suspended"),
        ):
            self.run_row(archive_row())
        self.assertIs(market.time, clock)
        self.assertIs(live_market_check.time, clock)

    def test_real_pricing_and_depth_freeze_order_before_partial_execution(self):
        row = archive_row()
        frozen = copy.deepcopy(row)
        clock = market.time
        with patch("aiohttp.ClientSession", side_effect=AssertionError("network")), \
                patch("market.Market", side_effect=AssertionError("client")), \
                patch.object(live_market_check, "refresh_technical_setup",
                             wraps=live_market_check.refresh_technical_setup) as pricing:
            result = self.run_row(row)
            pricing.assert_awaited_once()
        self.assertIs(market.time, clock)
        self.assertIs(live_market_check.time, clock)
        self.assertEqual(row, frozen)
        self.assertEqual(result, self.run_row(row))
        self.assertEqual(result["status"], "partial")
        self.assertEqual(Decimal(result["limit"]), 100)
        self.assertEqual(Decimal(result["requested"]), 1)
        self.assertEqual(Decimal(result["filled"]), Decimal("0.5"))
        self.assertEqual(Decimal(result["average_price"]), Decimal("99.98"))
        self.assertEqual(result["arrival_at"], NOW + 1)
        self.assertEqual(result["news_available_at"], CLOSE - 500)
        self.assertLessEqual(result["book_available_at"], result["decision_at"])
        self.assertLessEqual(result["arrival_book_available_at"], result["arrival_at"])
        json.dumps(result, allow_nan=False)

    def test_decision_cannot_see_later_book_or_reprice_the_limit(self):
        row = archive_row()
        row["books"].append(book(NOW + 1.001, asks=[["99.99", "100"]]))
        row["books"][1] = book(NOW + 1, asks=[["100.01", "100"]])
        result = self.run_row(row)
        self.assertEqual(result["status"], "unfilled")
        self.assertEqual(Decimal(result["filled"]), 0)
        self.assertEqual(Decimal(result["limit"]), 100)
        self.assertEqual(self.run_row(row, 0)["status"], "full")
        self.assertEqual(self.run_row(row, 999)["status"], "missing_data")

    def test_missing_depth_is_never_reported_as_zero_fill(self):
        for books in ([], [book(NOW + 1)], [book(NOW)], [book(NOW - 6), book(NOW + 1)],
                      [book(NOW), book(NOW + 1, asks=[])],
                      [book(NOW), {**book(NOW), "available_at": NOW + 1}]):
            with self.subTest(books=books):
                result = self.run_row({**archive_row(), "books": books})
                self.assertEqual(result["status"], "missing_data")
                self.assertNotIn("filled", result)
        self.assertEqual(self.run_row(archive_row(), 7000)["status"], "missing_data")

    def test_news_must_be_known_before_setup_and_have_a_closed_reaction_bar(self):
        for available in (NOW + 1, CLOSE - 10, CLOSE - 450):
            row = archive_row()
            row["news"]["available_at"] = available
            if available != CLOSE - 450:
                row["setup"]["event_known_at"] = available
            result = self.run_row(row)
            self.assertNotIn("requested", result)
            self.assertEqual(result["stage"], "news")
        row = archive_row()
        del row["news"]
        self.assertEqual(self.run_row(row)["status"], "missing_data")

    def test_chart_requires_no_news_and_expired_setup_is_not_filled(self):
        row = archive_row()
        row["kind"] = "chart"
        del row["news"], row["setup"]["event_known_at"]
        self.assertEqual(self.run_row(row, 0)["status"], "full")
        self.assertEqual(self.run_row(row, 240000)["status"], "expired")

    def test_production_spread_confirmation_and_minimum_size_block_entry(self):
        row = archive_row()
        row["books"][0] = book(NOW, bid="99")
        result = self.run_row(row)
        self.assertEqual(result["status"], "rejected")
        self.assertIn("Спред", result["reason"])
        row = archive_row()
        row["setup"]["confirmation_level"] = 99.90
        self.assertIn("подтверждения", self.run_row(row)["reason"])
        row = archive_row()
        row["rules"]["min_notional"] = "120"
        self.assertEqual(self.run_row(row)["reason"], "insufficient_free_quote_balance")
        self.assertEqual(self.run_row({**archive_row(), "spendable": 0})["reason"],
                         "insufficient_free_quote_balance")

    def test_checked_plan_caps_order_by_bid_depth_and_applies_lot_constraints(self):
        row = archive_row()
        row["books"][0]["bids"] = [["99.90", "0.45"], ["99.50", "4"]]
        result = self.run_row(row)
        self.assertEqual(Decimal(result["requested"]), Decimal("0.4"))
        self.assertEqual(result["status"], "full")
        row["books"][0]["bids"] = [["99.90", "0.1"]]
        self.assertEqual(self.run_row(row)["status"], "rejected")

    def test_future_rules_or_setup_and_invalid_book_are_never_accepted(self):
        for overrides in (
            {"setup_at": NOW + 1}, {"rules": {**archive_row()["rules"], "available_at": NOW + 1}},
            {"fee_rate": "NaN"}, {"books": [book(NOW, bid="101")]},
            {"books": [{**book(NOW), "source_at": NOW + 1}]},
            {"books": [{**book(NOW), "symbol": "BBB/USDT"}]},
            {"books": [book(NOW, asks=[["100", "1"], ["99.95", "1"]])]},
        ):
            with self.subTest(overrides=overrides):
                result = self.run_row({**archive_row(), **overrides}, 0)
                self.assertIn(result["status"], ("missing_data", "invalid_data"))
                self.assertNotIn("requested", result)

    def test_invalid_chronology_and_empty_archives_fail_explicitly(self):
        for rows, delay in (([], 0), ([archive_row()], -1), ([archive_row()], True),
                            ([archive_row(), {**archive_row(), "decision_at": NOW - 1}], 0)):
            with self.assertRaises(ValueError):
                replay(rows, latency_ms=delay)

    def test_future_data_cannot_change_the_output_even_when_corrupted(self):
        row = archive_row()
        expected = self.run_row(row)
        row["books"].insert(0, {"available_at": NOW + 1.001, "bids": [], "asks": "corrupted"})
        self.assertEqual(self.run_row(row), expected)
        row["books"][0]["available_at"] = NOW + 0.75
        self.assertEqual(self.run_row(row), expected)

    def test_explicit_headroom_and_missing_exchange_timestamp(self):
        row = archive_row()
        row.update(venue="binance", entry_headroom=True)
        for snapshot in row["books"]:
            del snapshot["source_at"]
        result = self.run_row(row)
        self.assertEqual(result["status"], "full")
        self.assertGreater(Decimal(result["limit"]), 100)
        self.assertEqual(result["symbol"], "AAA/USDT")
        self.assertEqual(result["venue"], "binance")
        self.assertEqual(result["book_time_quality"], "request")

    def test_confirmation_and_minimum_top_size_are_checked_for_minute_strategy(self):
        row = archive_row()
        row.update(kind="chart", decision_at=CLOSE + 121, setup_at=CLOSE + 120)
        del row["news"], row["setup"]["event_known_at"]
        row["setup"].update(strategy="continuation_v4", confirmed_at=CLOSE + 120, confirmation_level=99)
        row["books"] = [book(CLOSE + 121, asks=[["100", "0.05"], ["100.01", "4"]])]
        self.assertEqual(self.run_row(row, 0)["reason"], "top_of_book_below_venue_minimum")
        row["books"] = [book(CLOSE + 120)]
        self.assertIn("до минутного подтверждения", self.run_row(row, 0)["reason"])
        row["setup_at"] -= 1
        self.assertEqual(self.run_row(row, 0)["status"], "missing_data")

    def test_absent_or_malformed_fields_do_not_contaminate_the_next_row(self):
        row = archive_row()
        invalid = {**row, "setup": {**row["setup"], "stop": 101}}
        unavailable = {**row, "setup": None}
        empty = {**row, "books": None}
        ambiguous = {**row, "kind": "chart"}
        ineligible = {**row, "setup": {**row["setup"], "eligible": False}}
        results = replay([invalid, unavailable, empty, ambiguous, ineligible, row], latency_ms=0)
        self.assertEqual([item["status"] for item in results],
                         ["invalid_data", "missing_data", "missing_data", "invalid_data", "rejected", "full"])
        self.assertEqual(results[1]["stage"], "setup")
        self.assertEqual(results[-1]["row"], 6)


class HandlerReplayCliTests(unittest.TestCase):
    def test_stdin_archive_without_bot_config_or_clients(self):
        root = Path(__file__).resolve().parents[1]
        script = (
            "import runpy, sys\n"
            "def block_network(event, args):\n"
            "    if event in ('socket.__new__', 'socket.connect', 'socket.getaddrinfo', 'socket.sendto'):\n"
            "        raise AssertionError(event)\n"
            "sys.addaudithook(block_network)\n"
            "for name in ('news_live', 'config', 'telegram', 'ccxt'):\n"
            "    sys.modules[name] = None\n"
            "runpy.run_module('research_handler_replay', run_name='__main__')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script, "--latency-ms", "1000"],
            cwd=root, input=json.dumps(archive_row()) + "\n", capture_output=True,
            text=True, encoding="utf-8", timeout=30, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, "")
        self.assertEqual(json.loads(proc.stdout)["status"], "partial")

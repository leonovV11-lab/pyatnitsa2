import json
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import patch

import pandas as pd

from live_market_check import (
    analyze_reaction,
    inspect_market,
    observe_reaction,
    prepare_candidate,
    prepare_chart_candidate,
    refresh_plan,
    refresh_technical_setup,
)
from market import MarketError, Quote

SYMBOL = "ETH/USDT"
NOW = datetime(2026, 1, 1, 12, 1, tzinfo=UTC).timestamp()
BUDGET = 500.0
FEE = 0.001


def candles(interval):
    last_open = NOW // interval * interval - interval
    times = pd.date_range(
        end=pd.Timestamp(last_open, unit="s", tz="UTC"), periods=50, freq=f"{interval}s",
    )
    prices = pd.Series([100 + index * 0.09 + 0.5 * (index % 2) for index in range(50)])
    return pd.DataFrame(
        {"ts": times, "open": prices - 0.05, "close": prices, "high": prices + 0.1,
         "low": prices - 0.1, "volume": [100] * 49 + [300]},
    )


class BookFixture:
    exchange = "okx"

    def __init__(self):
        self.frames = {
            (SYMBOL, "5m"): candles(300),
            (SYMBOL, "15m"): candles(900),
            ("BTC/USDT", "5m"): candles(300),
            ("BTC/USDT", "15m"): candles(900),
        }
        self.book = Quote(SYMBOL, self.exchange, 104.90, 104.91, 20, 20, NOW)
        self.quote_calls = 0

    async def candles(self, symbol, timeframe, limit):
        return self.frames[symbol, timeframe].tail(limit)

    async def quote(self, symbol):
        self.quote_calls += 1
        if symbol != self.book.symbol:
            raise MarketError("Unknown symbol")
        return self.book


class LiveMarketTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.clock = self.enterContext(patch("time.time", return_value=NOW))
        self.market = BookFixture()

    async def inspect(self, known_at=NOW - 500):
        return await inspect_market(self.market, SYMBOL, known_at, BUDGET, FEE)

    async def test_snapshot_uses_completed_post_event_bars_and_fee_adjusted_plan(self):
        result, reason = await self.inspect()
        self.assertEqual(reason, "")
        assert result is not None
        evidence, plan = result["market"], result["plan"]
        frame = self.market.frames[SYMBOL, "5m"]
        self.assertEqual(evidence["first_post_event_open"], frame["ts"].iloc[-1].isoformat())
        self.assertAlmostEqual(evidence["move"], frame["close"].iloc[-1] / frame["open"].iloc[-1] - 1)
        self.assertAlmostEqual(plan["loss"], plan["qty"] * (plan["price"] * (1 + FEE) - plan["stop"] * (1 - FEE)))
        self.assertGreaterEqual(plan["ratio"], 1)
        self.assertEqual(plan["valid_until"], NOW + 5)
        json.dumps(result, allow_nan=False)

    async def test_prepare_candidate_returns_closed_candle_evidence_without_requesting_book(self):
        draft, reason = await prepare_candidate(self.market, SYMBOL, NOW - 500)
        self.assertEqual(reason, "")
        assert draft is not None
        self.assertEqual(set(draft), {"setup", "market"})
        self.assertEqual(draft["setup"]["snapshot_5m_close"], draft["market"]["latest_closed_at"])
        self.assertEqual(draft["market"]["direction"], "up")
        self.assertNotIn("book", draft["market"])
        self.assertEqual(self.market.quote_calls, 0)
        json.dumps(draft, allow_nan=False)

        plan, reason = await refresh_plan(self.market, draft["setup"], BUDGET, FEE)
        self.assertEqual(reason, "")
        self.assertIsNotNone(plan)
        self.assertEqual(self.market.quote_calls, 1)

    async def test_prepare_candidate_rejects_decline_without_requesting_book(self):
        frame = self.market.frames[SYMBOL, "5m"]
        frame.loc[frame.index[-1], "open"] = frame["close"].iloc[-1] + 0.05
        draft, reason = await prepare_candidate(self.market, SYMBOL, NOW - 500)
        self.assertIsNone(draft)
        self.assertIn("рост", reason)
        self.assertEqual(self.market.quote_calls, 0)

    async def test_chart_candidate_uses_closed_market_and_keeps_candle_expiry(self):
        draft, reason = await prepare_chart_candidate(self.market, SYMBOL)
        self.assertEqual(reason, "")
        assert draft is not None
        setup, observed = draft["setup"], draft["market"]
        self.assertEqual(setup["strategy"], "trend_v1")
        self.assertEqual(setup["snapshot_5m_close"], NOW - 60)
        self.assertEqual(observed["benchmark_symbol"], "BTC/USDT")
        self.assertTrue(observed["btc_bullish"])
        self.assertNotIn("event_known_at", setup)
        self.assertNotIn("reaction_pct", observed)
        self.assertEqual(self.market.quote_calls, 0)

        self.market.book = replace(self.market.book, bid=104.69, ask=104.70)
        plan, reason = await refresh_technical_setup(self.market, setup, FEE)
        self.assertEqual(reason, "")
        assert plan is not None
        self.assertEqual(plan["valid_until"], NOW + 240)
        self.clock.return_value = NOW + 240
        plan, reason = await refresh_technical_setup(self.market, setup, FEE)
        self.assertIsNone(plan)
        self.assertIn("свеч", reason)

    async def test_minute_mode_waits_then_uses_only_closed_minutes_above_support(self):
        setup = {"pattern_level": 104.2, "tp1": 105.5, "symbol": SYMBOL}
        with patch("live_market_check.continuation_candidate", return_value=setup):
            candidate, reason = await prepare_chart_candidate(self.market, SYMBOL, minute_confirmed_continuation=True)
            self.assertIsNone(candidate)
            self.assertIn("Ожидаются", reason)
            self.clock.return_value = NOW + 60
            frame = candles(60).tail(4).copy()
            frame["ts"] += pd.Timedelta(minutes=1)
            frame["low"], frame["close"] = 104.3, 104.5
            self.market.frames[SYMBOL, "1m"] = frame
            candidate, reason = await prepare_chart_candidate(self.market, SYMBOL, minute_confirmed_continuation=True)
            self.assertEqual(reason, "")
            assert candidate is not None
            self.assertEqual(candidate["setup"]["snapshot_5m_close"], NOW - 60)
            self.assertEqual(candidate["setup"]["confirmed_at"], NOW + 60)
            self.assertEqual(candidate["setup"]["strategy"], "continuation_v4")
            self.market.frames[SYMBOL, "1m"] = frame.iloc[:-1]
            candidate, reason = await prepare_chart_candidate(self.market, SYMBOL, minute_confirmed_continuation=True)
            self.assertIsNone(candidate)
            self.assertIn("последовательных", reason)

    async def test_chart_candidate_rejects_stale_benchmark(self):
        key = ("BTC/USDT", "15m")
        self.market.frames[key] = self.market.frames[key].iloc[:-1]
        draft, reason = await prepare_chart_candidate(self.market, SYMBOL)
        self.assertIsNone(draft)
        self.assertIn("BTC/USDT", reason)
        self.assertEqual(self.market.quote_calls, 0)

    async def test_chart_candidate_rejects_fresh_bearish_candle(self):
        frame = self.market.frames[SYMBOL, "5m"]
        frame.loc[frame.index[-1], "open"] = frame["close"].iloc[-1] + 0.05
        draft, reason = await prepare_chart_candidate(self.market, SYMBOL)
        self.assertIsNone(draft)
        self.assertIn("рост", reason)
        self.assertEqual(self.market.quote_calls, 0)

    async def test_combined_analysis_reuses_observation_and_one_candle_request_set(self):
        with patch.object(self.market, "candles", wraps=self.market.candles) as fetch:
            observation, observed_reason, draft, draft_reason = await analyze_reaction(
                self.market, SYMBOL, NOW - 500, want_candidate=True,
            )
        self.assertEqual((observed_reason, draft_reason), ("", ""))
        assert draft is not None
        self.assertIs(draft["market"], observation)
        self.assertCountEqual(
            [call.args[:2] for call in fetch.await_args_list],
            [(pair, timeframe) for pair in (SYMBOL, "BTC/USDT") for timeframe in ("5m", "15m")],
        )
        self.assertEqual(self.market.quote_calls, 0)

    async def test_observation_only_does_not_evaluate_trade_candidate(self):
        with patch("live_market_check.candidate_setups") as evaluate:
            observation, observed_reason, draft, draft_reason = await analyze_reaction(
                self.market, SYMBOL, NOW - 500, want_candidate=False,
            )
        evaluate.assert_not_called()
        self.assertIsNotNone(observation)
        self.assertEqual((observed_reason, draft, draft_reason), ("", None, ""))

    async def test_combined_analysis_shares_missing_market_reason(self):
        with patch.object(self.market, "candles", side_effect=MarketError("Data unavailable")):
            observation, observed_reason, draft, draft_reason = await analyze_reaction(
                self.market, SYMBOL, NOW - 500, want_candidate=True,
            )
        self.assertIsNone(observation)
        self.assertIsNone(draft)
        self.assertTrue(observed_reason)
        self.assertEqual(draft_reason, observed_reason)

    async def test_requires_a_full_candle_after_knowledge_time(self):
        result, reason = await self.inspect(NOW - 300)
        self.assertIsNone(result)
        self.assertIn("свеч", reason)
        self.assertEqual(self.market.quote_calls, 0)

    async def test_observes_decline_against_btc_without_a_book(self):
        frame = self.market.frames[SYMBOL, "5m"]
        frame.loc[frame.index[-1], "open"] = frame["close"].iloc[-1] + 0.05
        evidence, reason = await observe_reaction(self.market, SYMBOL, NOW - 500)
        self.assertEqual(reason, "")
        assert evidence is not None
        self.assertEqual(evidence["direction"], "down")
        self.assertLess(evidence["reaction_pct"], 0)
        self.assertGreater(evidence["btc_reaction_pct"], 0)
        self.assertEqual(evidence["latest_closed_at"], NOW - 60)
        self.assertEqual(self.market.quote_calls, 0)
        json.dumps(evidence, allow_nan=False)

    async def test_observes_flat_market(self):
        frame = self.market.frames[SYMBOL, "5m"]
        frame.loc[frame.index[-1], "open"] = frame["close"].iloc[-1]
        evidence, reason = await observe_reaction(self.market, SYMBOL, NOW - 500)
        self.assertEqual(reason, "")
        assert evidence is not None
        self.assertEqual(evidence["direction"], "flat")
        self.assertEqual(evidence["reaction_pct"], 0)
        self.assertEqual(self.market.quote_calls, 0)

    async def test_observation_waits_for_first_full_post_event_candle(self):
        evidence, reason = await observe_reaction(self.market, SYMBOL, NOW - 300)
        self.assertIsNone(evidence)
        self.assertIn("свеч", reason)
        self.assertEqual(self.market.quote_calls, 0)

    async def test_mixed_candle_jump_does_not_count(self):
        frame = self.market.frames[SYMBOL, "5m"]
        frame.loc[frame.index[-1], "open"] = frame["close"].iloc[-1] + 0.05
        self.assertGreater(frame["close"].iloc[-1], frame["close"].iloc[-3])
        result, reason = await self.inspect()
        self.assertIsNone(result)
        self.assertIn("рост", reason)

    async def test_rejects_missing_latest_benchmark_candle(self):
        key = ("BTC/USDT", "15m")
        self.market.frames[key] = self.market.frames[key].iloc[:-1]
        result, reason = await self.inspect()
        self.assertIsNone(result)
        self.assertIn("BTC", reason)

    async def test_benchmark_matches_the_quote_currency_on_the_same_venue(self):
        symbol = "ETH/USDC"
        for timeframe, seconds in (("5m", 300), ("15m", 900)):
            self.market.frames[symbol, timeframe] = candles(seconds)
            self.market.frames["BTC/USDC", timeframe] = candles(seconds)
        evidence, reason = await observe_reaction(self.market, symbol, NOW - 500)
        self.assertEqual(reason, "")
        assert evidence is not None
        self.assertEqual((evidence["venue"], evidence["benchmark_symbol"], evidence["quote_asset"]),
                         ("okx", "BTC/USDC", "USDC"))

    async def test_unavailable_or_self_quoted_benchmark_never_falls_back_to_usdt(self):
        with patch.object(self.market, "candles", wraps=self.market.candles) as fetch:
            evidence, reason = await observe_reaction(self.market, "ETH/BTC", NOW - 500)
            self.assertIsNone(evidence)
            self.assertIn("BTC", reason)
            fetch.assert_not_awaited()

        async def only_instrument(symbol, timeframe, _limit):
            if symbol != "ETH/USDC":
                raise MarketError("benchmark not available on this venue")
            return candles(300 if timeframe == "5m" else 900)

        with patch.object(self.market, "candles", side_effect=only_instrument) as fetch:
            evidence, reason = await observe_reaction(self.market, "ETH/USDC", NOW - 500)
        self.assertIsNone(evidence)
        self.assertIn("BTC/USDC", reason)
        self.assertNotIn("BTC/USDT", {call.args[0] for call in fetch.await_args_list})

    async def test_market_unavailability_returns_watch_reason(self):
        with patch.object(self.market, "candles", side_effect=MarketError("Data unavailable")):
            result, reason = await self.inspect()
        self.assertIsNone(result)
        self.assertTrue(reason)

    async def test_revalidates_price_and_current_top_of_book_size(self):
        result, _ = await self.inspect()
        assert result is not None
        setup = result["setup"]
        self.market.book = replace(self.market.book, bid=104.91, ask=104.92, observed_at=NOW + 1)
        self.clock.return_value = NOW + 1
        plan, reason = await refresh_plan(self.market, setup, BUDGET, FEE)
        self.assertEqual(reason, "")
        assert plan is not None
        self.assertEqual(plan["price"], 104.92)
        self.assertEqual(self.market.quote_calls, 2)
        self.market.book = replace(self.market.book, bid_size=0.001)
        plan, reason = await refresh_plan(self.market, setup, BUDGET, FEE)
        self.assertIsNone(plan)
        self.assertIn("объём", reason)

    async def test_rejects_setup_superseded_by_another_closed_candle(self):
        result, _ = await self.inspect()
        assert result is not None
        self.clock.return_value = NOW + 240
        self.market.book = replace(self.market.book, observed_at=NOW + 240)
        plan, reason = await refresh_plan(self.market, result["setup"], BUDGET, FEE)
        self.assertIsNone(plan)
        self.assertIn("свеч", reason)
        self.assertEqual(self.market.quote_calls, 1)

    async def test_rechecks_latest_closed_candle_after_requesting_book(self):
        result, _ = await self.inspect()
        assert result is not None

        async def book_at_boundary(*_):
            self.clock.return_value = NOW + 240
            return replace(self.market.book, observed_at=NOW + 240)

        with patch.object(self.market, "quote", side_effect=book_at_boundary):
            plan, reason = await refresh_plan(self.market, result["setup"], BUDGET, FEE)
        self.assertIsNone(plan)
        self.assertIn("свеч", reason)

    async def test_rejects_stale_book(self):
        self.market.book = replace(self.market.book, observed_at=NOW - 6)
        result, reason = await self.inspect()
        self.assertIsNone(result)
        self.assertIn("котировк", reason)

    def technical_fixture(self):
        self.market.book = Quote(SYMBOL, self.market.exchange, 99.95, 100, 0.01, 0.02, NOW)
        return {"symbol": SYMBOL, "strategy": "trend_v1", "score": 80, "reference": 100,
                "atr": 1, "stop": 99, "tp1": 101.7, "tp2": 102.3,
                "snapshot_5m_close": NOW - 60, "event_known_at": NOW - 500}

    async def test_technical_levels_use_stressed_per_unit_ratio_without_sizing(self):
        levels, reason = await refresh_technical_setup(self.market, self.technical_fixture(), FEE)
        self.assertEqual(reason, "")
        assert levels is not None
        self.assertEqual(set(levels), {"price", "stop", "tp1", "tp2", "entry_min", "entry_max", "stressed_ratio",
                                       "fee_rate", "extra_cost_per_side", "quote_observed_at", "valid_until",
                                       "quote_asset"})
        self.assertEqual(levels["price"], 100)
        self.assertEqual(levels["entry_min"], 99.5)
        self.assertEqual(levels["entry_max"], 100)
        self.assertEqual(levels["fee_rate"], FEE)
        self.assertEqual(levels["extra_cost_per_side"], 0.001)
        self.assertAlmostEqual(levels["stressed_ratio"], (102 * 0.998 - 100 * 1.002) / (100 * 1.002 - 99 * 0.998))
        self.assertEqual(levels["quote_asset"], "USDT")
        self.assertEqual(levels["quote_observed_at"], NOW)
        self.assertEqual(levels["valid_until"], NOW + 240)
        self.assertEqual(self.market.quote_calls, 1)
        json.dumps(levels, allow_nan=False)

    async def test_optional_headroom_stays_between_snapshot_and_economic_cap(self):
        setup = self.technical_fixture()
        levels, reason = await refresh_technical_setup(self.market, setup, FEE, allow_entry_headroom=True)
        self.assertEqual(reason, "")
        assert levels is not None
        self.assertEqual(levels["price"], 100)
        self.assertTrue(levels["entry_headroom"])
        self.assertGreater(levels["entry_max"], levels["price"])
        maximum = (102 + 99) * (1 - 0.002) / (2 * (1 + 0.002))
        self.assertLess(levels["entry_max"], maximum)
        self.assertEqual(levels["valid_until"], NOW + 240)

    async def test_continuation_requires_relative_strength_and_structural_targets(self):
        blank, _ = await prepare_chart_candidate(self.market, SYMBOL, experimental_continuation=True)
        self.assertIsNone(blank)

        btc = self.market.frames[("BTC/USDT", "15m")]
        btc["close"] = 100 + (btc["close"] - 100) / 10
        result, reason = await prepare_chart_candidate(self.market, SYMBOL, experimental_continuation=True)
        self.assertEqual(reason, "")
        assert result is not None
        setup = result["setup"]
        self.assertEqual(setup["strategy"], "continuation_v2")
        self.assertEqual(setup["pattern"], "breakout")
        self.assertGreater(setup["relative_return_pct"], 0)
        self.assertLess(setup["stop"], setup["reference"])
        self.assertLess(setup["reference"], setup["tp1"])

    async def test_confirmed_continuation_uses_the_next_closed_candle_and_rejects_lost_support(self):
        btc = self.market.frames[("BTC/USDT", "15m")]
        btc["close"] = 100 + (btc["close"] - 100) / 10
        original, _ = await prepare_chart_candidate(self.market, SYMBOL, experimental_continuation=True)
        assert original is not None
        seed = original["setup"]
        support = seed["pattern_level"]
        self.assertGreater(seed["tp1"], support)
        five = self.market.frames[(SYMBOL, "5m")]
        next_open = five["ts"].iloc[-1] + pd.Timedelta(minutes=5)
        next_close = (support + seed["tp1"]) / 2
        holding = {
            "ts": next_open, "open": next_close, "close": next_close,
            "high": next_close, "low": support, "volume": 100,
        }
        expanded = pd.concat([five, pd.DataFrame([holding])], ignore_index=True)
        self.market.frames[(SYMBOL, "5m")] = expanded
        self.market.frames[("BTC/USDT", "5m")] = expanded
        self.clock.return_value = NOW + 300

        draft, reason = await prepare_chart_candidate(self.market, SYMBOL, confirmed_continuation=True)
        self.assertEqual(reason, "")
        assert draft is not None
        setup = draft["setup"]
        self.assertEqual(setup["strategy"], "continuation_v3")
        self.assertEqual(setup["confirmation_level"], support)
        self.assertEqual(setup["stop"], seed["stop"])
        self.assertEqual(setup["tp1"], seed["tp1"])
        self.assertEqual(setup["snapshot_5m_close"], (next_open + pd.Timedelta(minutes=5)).timestamp())

        expanded.loc[expanded.index[-1], "low"] = support - 0.01
        rejected, reason = await prepare_chart_candidate(self.market, SYMBOL, confirmed_continuation=True)
        self.assertIsNone(rejected)
        self.assertIn("уровня", reason)

    async def test_technical_setup_rejects_base_edge_that_vanishes_under_stress(self):
        setup = {**self.technical_fixture(), "tp1": 101.2, "tp2": 101.8}
        self.market.book = replace(self.market.book, bid_size=20, ask_size=20)
        unstressed, _ = await refresh_plan(self.market, setup, BUDGET, FEE)
        self.assertIsNotNone(unstressed)
        defensive, reason = await refresh_technical_setup(self.market, setup, FEE)
        self.assertIsNone(defensive)
        self.assertTrue(reason)

    async def test_technical_setup_rejects_stale_book_and_candle_rollover(self):
        setup = self.technical_fixture()
        self.market.book = replace(self.market.book, observed_at=NOW - 6)
        result, reason = await refresh_technical_setup(self.market, setup, FEE)
        self.assertIsNone(result)
        self.assertIn("котировк", reason)

        async def book_at_boundary(*_):
            self.clock.return_value = NOW + 240
            return replace(self.market.book, observed_at=NOW + 240)

        with patch.object(self.market, "quote", side_effect=book_at_boundary):
            result, reason = await refresh_technical_setup(self.market, setup, FEE)
        self.assertIsNone(result)
        self.assertIn("свеч", reason)

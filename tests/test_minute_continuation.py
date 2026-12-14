import unittest
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pandas as pd

from continuation_strategy import (
    MINUTE_CONFIRMED_CONTINUATION,
    confirm_minute_continuation,
)
from live_market_check import minimum_order_block_reason, refresh_technical_setup
from market import InstrumentRules, Quote

ORIGIN = 1_800_000_000
SYMBOL = "ETH/USDT"


def setup() -> dict:
    return {"symbol": SYMBOL, "reference": 100, "atr": 2, "stop": 98, "tp1": 104, "tp2": 108,
            "score": 80, "strategy": "continuation_v2", "snapshot_5m_close": ORIGIN, "pattern_level": 99.8}


def minute_frame(*opens: int) -> pd.DataFrame:
    return pd.DataFrame({
        "ts": pd.to_datetime(opens, unit="s", utc=True), "low": 99.9, "close": 100, "volume": 1,
    })


class MinuteContinuationTests(unittest.TestCase):
    def test_needs_two_closed_minutes_and_preserves_origin_and_stop(self):
        bars = minute_frame(ORIGIN - 60, ORIGIN, ORIGIN + 60, ORIGIN + 120)
        bars.loc[3, "low"] = 97
        self.assertIsNone(confirm_minute_continuation(setup(), bars, as_of=ORIGIN + 119)[0])
        candidate, reason = confirm_minute_continuation(setup(), bars, as_of=ORIGIN + 120)
        self.assertEqual(reason, "")
        assert candidate is not None
        self.assertEqual(candidate["strategy"], MINUTE_CONFIRMED_CONTINUATION)
        self.assertEqual(candidate["snapshot_5m_close"], ORIGIN)
        self.assertEqual(candidate["confirmed_at"], ORIGIN + 120)
        self.assertEqual(candidate["confirmation_level"], 99.8)
        self.assertEqual(candidate["stop"], 98)
        # The third minute's failed support is considered only once it has closed.
        self.assertIsNone(confirm_minute_continuation(setup(), bars, as_of=ORIGIN + 180)[0])
        self.assertIsNone(confirm_minute_continuation(setup(), bars, as_of=ORIGIN + 300)[0])

    def test_earlier_target_close_cannot_be_retried_on_later_pullback(self):
        bars = minute_frame(ORIGIN, ORIGIN + 60, ORIGIN + 120)
        for index in (0, 1):
            with self.subTest(index=index):
                touched = bars.copy()
                touched.loc[index, "close"] = setup()["tp1"]
                for elapsed in (120, 180):
                    candidate, reason = confirm_minute_continuation(setup(), touched, as_of=ORIGIN + elapsed)
                    self.assertIsNone(candidate)
                    self.assertIn("первой цели", reason)

    def test_gap_duplicate_and_no_trade_do_not_confirm(self):
        samples = (minute_frame(ORIGIN, ORIGIN + 120), minute_frame(ORIGIN, ORIGIN, ORIGIN + 60),
                   minute_frame(ORIGIN, ORIGIN + 60).assign(volume=[1, 0]))
        for bars in samples:
            with self.subTest(bars=bars):
                self.assertIsNone(confirm_minute_continuation(setup(), bars, as_of=ORIGIN + 120)[0])


class MinuteContinuationPricingTests(unittest.IsolatedAsyncioTestCase):
    async def test_pricing_waits_for_confirmation_and_fresh_post_confirmation_quote(self):
        floor = {**setup(), "strategy": MINUTE_CONFIRMED_CONTINUATION,
                 "confirmation_level": 99.8, "confirmed_at": ORIGIN + 120}
        market = SimpleNamespace(exchange="okx")
        quote = Quote(SYMBOL, "okx", 99.9, 100, 1, 1, ORIGIN + 119)
        with patch("time.time", return_value=ORIGIN + 119):
            self.assertIsNone((await refresh_technical_setup(market, floor, 0.002, quote=quote))[0])
        with patch("time.time", return_value=ORIGIN + 120):
            self.assertIsNone((await refresh_technical_setup(market, floor, 0.002, quote=quote))[0])
            plan, reason = await refresh_technical_setup(
                market, floor, 0.002, quote=replace(quote, observed_at=ORIGIN + 120),
            )
        self.assertEqual(reason, "")
        assert plan is not None
        self.assertEqual(plan["confirmation_level"], 99.8)
        self.assertEqual(plan["confirmed_at"], ORIGIN + 120)
        self.assertEqual(plan["valid_until"], ORIGIN + 300)

    @patch("time.time", return_value=ORIGIN + 120)
    async def test_top_of_book_covers_at_least_the_venue_minimum_in_both_directions(self, _clock):
        rules = InstrumentRules(
            "okx", SYMBOL, "ETH-USDT", "ETH", "USDT", Decimal("0.01"), Decimal("0.001"),
            Decimal("0.01"), None, min_notional=Decimal(5),
        )
        market = SimpleNamespace(exchange="okx", instrument_rules=AsyncMock(return_value=rules))
        plan = {"quote_asset": "USDT", "entry_min": 100}
        quote = Quote(SYMBOL, "okx", 99.9, 100, 0.051, 0.05, ORIGIN + 120)
        self.assertFalse(await minimum_order_block_reason(market, SYMBOL, plan, Decimal(100), quote=quote))
        self.assertEqual(
            await minimum_order_block_reason(market, SYMBOL, plan, Decimal(100), quote=replace(quote, bid_size=0.05)),
            "top_of_book_below_venue_minimum",
        )
        self.assertEqual(
            await minimum_order_block_reason(market, SYMBOL, plan, Decimal(100), quote=replace(quote, ask_size=0.049)),
            "top_of_book_below_venue_minimum",
        )

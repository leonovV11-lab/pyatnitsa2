import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from live_market_check import refresh_technical_setup
from live_position_ops import PositionOperations
from market import MarketError, OrderBook, Quote

_NOW = 1_800_000_000.0


def _setup(level):
    return {
        "symbol": "BTC/USDT", "reference": 100, "atr": 2, "stop": 98, "tp1": 104, "tp2": 108,
        "score": 80, "strategy": "continuation_v3", "snapshot_5m_close": _NOW, "confirmation_level": level,
    }


class EntryConfirmationTests(unittest.IsolatedAsyncioTestCase):
    @patch("time.time", return_value=_NOW)
    async def test_price_in_range_still_requires_confirmed_bid_and_persists_floor(self, _clock):
        market = SimpleNamespace(exchange="okx")
        quote = Quote("BTC/USDT", "okx", 99.9, 100, 1, 1, _NOW)
        plan, reason = await refresh_technical_setup(market, _setup(99.8), 0.002, quote=quote)
        self.assertEqual(reason, "")
        assert plan is not None
        self.assertEqual(plan["confirmation_level"], 99.8)
        self.assertEqual(plan["entry_min"], 99.8)
        rejected, reason = await refresh_technical_setup(market, _setup(99.9), 0.002, quote=quote)
        self.assertIsNone(rejected)
        self.assertIn("Уровень подтверждения", reason)

    @patch("time.time", return_value=_NOW)
    async def test_no_reader_recheck_uses_live_bid_and_checks_depth_age(self, _clock):
        symbol, venue = "BTC/USDT", "okx"
        card = {"symbol": symbol, "venue": venue, "session_id": "valid", "id": "setup",
                "plan": {"entry_min": 99.8, "entry_max": 100.1, "confirmation_level": 99.8}}
        active = SimpleNamespace(id="valid", budget=1000, starting_holdings=())
        market = SimpleNamespace(depth=AsyncMock())
        ops = SimpleNamespace(
            sessions=SimpleNamespace(active=lambda *args, **kwargs: active),
            route="telegram",
            is_current=lambda *args: True,
            ledger=SimpleNamespace(get=lambda *args: None),
            markets={venue: market},
            readers={},
        )

        def depth(bid: str, observed: float):
            return OrderBook(
                symbol, venue, ((Decimal(bid), Decimal(1)),), ((Decimal(100), Decimal(1)),), observed, observed,
            )

        market.depth.return_value = depth("99.75", _NOW)
        with self.assertRaisesRegex(MarketError, "Уровень подтверждения"):
            await PositionOperations._recheck(ops, card)
        market.depth.return_value = depth("99.90", _NOW - 6)
        stale = await PositionOperations._recheck(ops, card)
        self.assertIn("вышла за условия", stale.text)
        market.depth.return_value = depth("99.90", _NOW)
        accepted = await PositionOperations._recheck(ops, card)
        self.assertIn("текущая цена покупки", accepted.text)

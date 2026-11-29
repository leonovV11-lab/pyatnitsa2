import hmac
import os
import unittest
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

from live_execution_ledger import Fill
from live_session_pnl import FillHistoryUnavailable
from live_venue_readers import BinanceVenueReader, OkxVenueReader, configured_readers

NOW = 1_800_000_015.0


def trade(order=2, identity=3, **updates):
    return {
        "symbol": "BTCUSDT", "id": identity, "orderId": order, "isBuyer": True,
        "qty": "0.10", "price": "100.5", "commission": "0.004",
        "commissionAsset": "BNB", "time": int((NOW - 20) * 1000), **updates,
    }


def okx_trade(**updates):
    return {
        "instId": "BTC-USDT", "instType": "SPOT", "billId": "3", "ordId": "2",
        "side": "sell", "fillSz": "0.10", "fillPx": "101", "fee": "-0.004",
        "feeCcy": "USDT", "fillTime": str(int((NOW - 20) * 1000)), **updates,
    }


class VenueReaderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch("live_venue_readers.time.time", return_value=NOW))
        self.http = MagicMock()
        self.response = self.http.get.return_value.__aenter__.return_value
        self.response.status = 200
        self.response.json = AsyncMock()
        self.okx = OkxVenueReader(self.http, "openapi.okx.com", "fixture-key", "fixture-secret", "fixture-passphrase")
        self.binance = BinanceVenueReader(self.http, "fixture-key", "fixture-secret")

    async def test_binance_reads_exact_order_signed_on_fixed_host_and_preserves_fee_asset(self):
        self.response.json.return_value = [trade()]
        fills = await self.binance.read("BTC/USDT", start=NOW - 30, order="2")
        self.assertEqual(fills, [Fill("3", "2", "buy", Decimal("0.10"), Decimal("100.5"),
                                     Decimal("-0.004"), "BNB", NOW - 20)])
        args, request = self.http.get.call_args
        url = urlsplit(args[0])
        self.assertEqual((url.netloc, url.path), ("api.binance.com", "/api/v3/myTrades"))
        query, signature = url.query.rsplit("&signature=", 1)
        self.assertEqual(signature, hmac.digest(b"fixture-secret", query.encode(), "sha256").hex())
        self.assertEqual(parse_qs(query)["orderId"], ["2"])
        self.assertNotIn("startTime", parse_qs(query))
        self.assertFalse(request["allow_redirects"])

    async def test_okx_read_checks_order_and_signed_scope(self):
        self.response.json.return_value = {"code": "0", "data": [okx_trade()]}
        fills = await self.okx.read("BTC/USDT", start=NOW - 30, order="2")
        self.assertEqual(fills[0].side, "sell")
        url = urlsplit(self.http.get.call_args.args[0])
        self.assertEqual(url.path, "/api/v5/trade/fills-history")
        params = parse_qs(url.query)
        self.assertEqual(params["ordId"], ["2"])
        self.assertEqual(params["instId"], ["BTC-USDT"])
        self.response.json.return_value = {"code": "0", "data": [okx_trade(ordId="4")]}
        with self.assertRaises(FillHistoryUnavailable):
            await self.okx.read("BTC/USDT", start=NOW - 30, order="2")
        self.response.json.return_value = {"code": "0", "data": [okx_trade(instType="MARGIN")]}
        with self.assertRaises(FillHistoryUnavailable):
            await self.okx.read("BTC/USDT", start=NOW - 30)

    async def test_binance_order_pages_and_fails_closed_on_ambiguous_window(self):
        self.response.json.side_effect = [
            [trade(identity=i) for i in range(1000)], [trade(identity=1000)],
            [trade(identity=i) for i in range(1000)],
        ]
        fills = await self.binance.read("BTC/USDT", start=NOW - 30, order="2")
        self.assertEqual(len(fills), 1001)
        params = parse_qs(urlsplit(self.http.get.call_args.args[0]).query)
        self.assertEqual(params["fromId"], ["1000"])
        with self.assertRaises(FillHistoryUnavailable):
            await self.binance.read("BTC/USDT", start=NOW - 30)

    async def test_foreign_execution_and_redirect_fail_without_returning_partial_results(self):
        self.response.json.return_value = [trade(), trade(identity=4, symbol="ETHUSDT")]
        with self.assertRaises(FillHistoryUnavailable):
            await self.binance.read("BTC/USDT", start=NOW - 30)
        self.response.status = 302
        with self.assertRaises(FillHistoryUnavailable):
            await self.binance.balance("USDT")

    async def test_balances_are_native_usable_amounts(self):
        self.response.json.return_value = {"code": "0", "data": [
            {"details": [{"ccy": "USDT", "availBal": "2.5", "cashBal": "2.4", "liab": ""}]},
        ]}
        self.assertEqual(await self.okx.balance("USDT"), Decimal("2.4"))
        self.assertEqual(urlsplit(self.http.get.call_args.args[0]).path, "/api/v5/account/balance")
        self.response.json.return_value = {"balances": [{"asset": "USDT", "free": "2.4", "locked": "11"}]}
        self.assertEqual(await self.binance.balance("USDT"), Decimal("2.4"))
        self.assertEqual(await self.binance.balance("USDC"), Decimal(0))
        self.response.json.return_value = {"balances": [{"asset": "USDT", "free": "NaN"}]}
        with self.assertRaises(FillHistoryUnavailable):
            await self.binance.balance("USDT")

    def test_configured_readers_do_not_substitute_credentials_across_venues(self):
        self.assertNotEqual(self.okx.account, self.binance.account)
        self.assertNotIn("fixture-key", self.okx.account)
        with patch.dict(os.environ, {"BINANCE_READ_KEY": "fixture-key", "BINANCE_READ_SECRET": "fixture-secret"}, clear=True):
            self.assertEqual(set(configured_readers(self.http)), {"binance"})
        with patch.dict(os.environ, {"BINANCE_READ_KEY": "fixture-key"}, clear=True):
            self.assertEqual(configured_readers(self.http), {})

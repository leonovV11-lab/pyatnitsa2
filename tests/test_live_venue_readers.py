import hmac
import os
import unittest
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlsplit

from live_execution_ledger import Fill, OrderLink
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

    async def test_okx_wallet_reads_trading_cash_and_funding_separately(self):
        self.response.json.side_effect = [
            {"code": "0", "data": [{"uid": "820", "perm": "read_only"}]},
            {"code": "0", "data": [{"details": [
                {"ccy": "USDT", "cashBal": "12.5", "availBal": "20", "liab": ""},
                {"ccy": "BTC", "cashBal": "0.02", "availBal": "0.001", "liab": "0"},
                {"ccy": "ETH", "cashBal": "1.5", "availBal": "1", "liab": "1"},
                {"ccy": "EUR", "cashBal": "12", "availBal": "", "liab": ""},
            ]}]},
            {"code": "0", "data": [
                {"ccy": "ETH", "bal": "0.8", "availBal": "0.6", "frozenBal": "0.2"},
                {"ccy": "USDT", "bal": "30", "availBal": "30", "frozenBal": "0"},
            ]},
        ]
        snapshot = await self.okx.wallet()
        self.assertEqual(snapshot.available_usdt, Decimal("12.5"))
        self.assertEqual(snapshot.holdings, (
            ("BTC", Decimal("0.02")), ("ETH", Decimal("1.5")), ("EUR", Decimal(12)), ("USDT", Decimal("12.5")),
        ))
        self.assertEqual(snapshot.available_by_asset, (("BTC", Decimal("0.001")), ("USDT", Decimal("12.5"))))
        self.assertEqual(snapshot.funding_holdings, (("ETH", Decimal("0.8")), ("USDT", Decimal(30))))
        urls = [urlsplit(call.args[0]) for call in self.http.get.call_args_list]
        self.assertEqual([(url.path, url.query) for url in urls], [
            ("/api/v5/account/config", ""), ("/api/v5/account/balance", ""), ("/api/v5/asset/balances", ""),
        ])

    async def test_okx_wallet_can_skip_funding_for_a_trading_cash_snapshot(self):
        self.response.json.side_effect = [
            {"code": "0", "data": [{"uid": "820", "perm": "read_only"}]},
            {"code": "0", "data": [{"details": [
                {"ccy": "USDT", "cashBal": "12.5", "availBal": "12.5", "liab": "1"},
            ]}]},
        ]
        snapshot = await self.okx.wallet(include_funding=False)
        self.assertEqual(snapshot.available_usdt, Decimal(0))
        self.assertEqual(snapshot.available_by_asset, ())
        self.assertIsNone(snapshot.funding_holdings)
        self.assertEqual(self.http.get.call_count, 2)

    async def test_okx_funding_failure_preserves_trading_cash_and_empty_success_is_distinct(self):
        trading = {"code": "0", "data": [{"details": [
            {"ccy": "USDT", "cashBal": "12.5", "availBal": "3", "liab": ""},
        ]}]}
        self.response.json.side_effect = [
            {"code": "0", "data": [{"uid": "820", "perm": "read_only"}]},
            trading, TimeoutError(),
            trading, {"code": "0", "data": [{"ccy": "USDT", "bal": "NaN"}]},
            trading, {"code": "0", "data": []},
        ]
        snapshots = [await self.okx.wallet() for _ in range(3)]
        self.assertEqual([snapshot.funding_holdings for snapshot in snapshots], [None, None, ()])
        for snapshot in snapshots:
            self.assertEqual(snapshot.available_usdt, Decimal(3))
            self.assertEqual(snapshot.available_by_asset, (("USDT", Decimal(3)),))

    async def test_okx_rejects_missing_or_overprivileged_key(self):
        for permissions in (None, "trade", "read_only,trade", "read_only,withdraw", "read_only,other"):
            with self.subTest(permissions=permissions):
                self.response.json.return_value = {"code": "0", "data": [{"uid": "820", "perm": permissions}]}
                before = self.http.get.call_count
                with self.assertRaises(FillHistoryUnavailable):
                    await self.okx.wallet()
                self.assertEqual(self.http.get.call_count, before + 1)
                self.assertEqual(urlsplit(self.http.get.call_args.args[0]).path, "/api/v5/account/config")

    async def test_okx_session_report_checks_read_permission_before_fills(self):
        self.response.json.return_value = {"code": "0", "data": [{"uid": "820", "perm": "read_only,trade"}]}
        with self.assertRaises(FillHistoryUnavailable):
            await self.okx.report(start=NOW - 60, end=NOW)
        self.http.get.assert_called_once()
        self.assertEqual(urlsplit(self.http.get.call_args.args[0]).path, "/api/v5/account/config")

    async def test_binance_wallet_keeps_locked_assets_separate_from_free_usdt(self):
        self.response.json.return_value = {"balances": [
            {"asset": "USDT", "free": "2.4", "locked": "11"},
            {"asset": "BTC", "free": "0", "locked": "0.002"},
        ]}
        snapshot = await self.binance.wallet()
        self.assertEqual(snapshot.available_usdt, Decimal("2.4"))
        self.assertEqual(snapshot.holdings, (("BTC", Decimal("0.002")), ("USDT", Decimal("13.4"))))
        self.assertEqual(snapshot.available_by_asset, (("USDT", Decimal("2.4")),))
        self.assertIsNone(snapshot.funding_holdings)
        self.response.json.return_value["balances"].append({"asset": "BTC", "free": "0", "locked": "0"})
        with self.assertRaises(FillHistoryUnavailable):
            await self.binance.wallet()

    async def test_order_details_read_once_on_native_get_with_remaining_and_terminal_status(self):
        self.response.json.return_value = {
            "symbol": "BTCUSDT", "orderId": 2, "origQty": "1.4", "executedQty": "1.1",
            "status": "PARTIALLY_FILLED", "side": "BUY", "time": int((NOW - 40) * 1000),
            "type": "LIMIT", "price": "123.4",
        }
        state = await self.binance.order_state("BTC/USDT", "2")
        self.assertEqual((state.remaining, state.executed, state.terminal), (Decimal("0.3"), Decimal("1.1"), False))
        self.assertEqual((state.created_at, state.observed_at), (NOW - 40, NOW))
        self.assertEqual(state.limit_price, Decimal("123.4"))
        self.assertEqual(urlsplit(self.http.get.call_args.args[0]).path, "/api/v3/order")
        self.response.json.return_value["orderId"] = 123
        with self.assertRaises(FillHistoryUnavailable):
            await self.binance.order_state("BTC/USDT", "2")

        self.response.json.return_value = {"code": "0", "data": [{
            "instType": "SPOT", "instId": "BTC-USDT", "ordId": "2", "sz": "100",
            "ordType": "market", "accFillSz": "0.002", "state": "partially_filled", "side": "buy",
            "tradeQuoteCcy": "USDT", "tgtCcy": "quote_ccy", "cTime": str(int((NOW - 60) * 1000)),
        }]}
        state = await self.okx.order_state("BTC/USDT", "2")
        self.assertEqual((state.remaining, state.executed, state.terminal), (None, Decimal("0.002"), False))
        self.assertIsNone(state.limit_price)
        self.assertEqual(urlsplit(self.http.get.call_args.args[0]).path, "/api/v5/trade/order")
        self.response.json.return_value["data"][0]["state"] = "canceled"
        state = await self.okx.order_state("BTC/USDT", "2")
        self.assertEqual((state.remaining, state.executed, state.terminal), (Decimal(0), Decimal("0.002"), True))

    async def test_exact_order_can_read_available_fills_beyond_card_retention_window(self):
        start = NOW - 120 * 86400
        self.response.json.return_value = {"code": "0", "data": [okx_trade()]}
        fills = await self.okx.read("BTC/USDT", start=start, order="2")
        self.assertEqual(len(fills), 1)
        params = parse_qs(urlsplit(self.http.get.call_args.args[0]).query)
        self.assertGreater(int(params["begin"][0]), int(start * 1000))
        with self.assertRaises(FillHistoryUnavailable):
            await self.okx.read("BTC/USDT", start=start)
        self.response.json.return_value = [trade()]
        self.assertEqual(len(await self.binance.read("BTC/USDT", start=start, order="2")), 1)

    async def test_stable_id_uses_verified_account_uid_and_not_key_or_parent_uid(self):
        self.response.json.return_value = {"code": "0", "data": [{"uid": "820", "mainUid": "819", "perm": "read_only"}]}
        first = await self.okx.verified_account()
        self.assertEqual(urlsplit(self.http.get.call_args.args[0]).path, "/api/v5/account/config")
        second_reader = OkxVenueReader(self.http, "openapi.okx.com", "new-fixture-key", "secret", "passphrase")
        second = await second_reader.verified_account()
        self.assertNotEqual(first.credential, second.credential)
        self.assertEqual(first.stable, second.stable)
        self.assertRegex(first.stable, r"^uid:[a-f0-9]{64}$")
        await second_reader.verified_account()
        self.assertEqual(self.http.get.call_count, 2)
        self.response.json.return_value = {"code": "0", "data": [{"uid": "821", "mainUid": "819", "perm": "read_only"}]}
        different_reader = OkxVenueReader(self.http, "openapi.okx.com", "different-fixture-key", "secret", "passphrase")
        self.assertNotEqual(first.stable, (await different_reader.verified_account()).stable)
        self.response.json.return_value = {"uid": 820, "accountType": "SPOT"}
        self.assertNotEqual(first.stable, (await self.binance.verified_account()).stable)

    async def test_read_link_resumes_on_binance_native_id_and_can_rewind_to_recover_a_gap(self):
        link = OrderLink(
            "owner", "signal", 1, "binance", "BTC/USDT", self.binance.account, "2", "buy",
            NOW - 45, NOW - 22, Decimal(1), False, NOW - 15, Decimal("0.4"), False,
            latest_fill_id="6", recorded_quantity=Decimal("0.2"),
        )
        self.response.json.return_value = [trade(identity=7)]
        self.assertEqual((await self.binance.read_link(link))[0].id, "7")
        params = parse_qs(urlsplit(self.http.get.call_args.args[0]).query)
        self.assertEqual(params["fromId"], ["6"])
        self.response.json.return_value = [trade(identity=5, time=int((NOW - 35) * 1000)), trade(identity=7)]
        self.assertEqual([fill.id for fill in await self.binance.read_link(link, incremental=False)], ["5", "7"])
        params = parse_qs(urlsplit(self.http.get.call_args.args[0]).query)
        self.assertEqual(params["fromId"], ["0"])

    async def test_binance_reads_historical_window_using_canonical_unicode_instrument(self):
        start = NOW - 3 * 86400
        end = start + 23 * 3600
        self.response.json.return_value = [
            trade(symbol="币安人生USDC", commissionAsset="币安人生", time=int((start + 5) * 1000)),
            trade(identity=4, symbol="币安人生USDC", time=int((end + 1) * 1000)),
        ]
        fills = await self.binance.read("币安人生/USDC", start=start, end=end)
        self.assertEqual([(fill.id, fill.fee_currency) for fill in fills], [("3", "币安人生")])
        params = parse_qs(urlsplit(self.http.get.call_args.args[0]).query)
        self.assertEqual(params["symbol"], ["币安人生USDC"])
        self.assertEqual((params["startTime"], params["endTime"]), ([str(int(start * 1000))], [str(int(end * 1000))]))
        with self.assertRaises(FillHistoryUnavailable):
            await self.binance.read("币安人生/USDC", start=start, end=end + 7200)
        with self.assertRaises(FillHistoryUnavailable):
            await self.binance.read("币安人生&/USDC", start=start, end=end)

    async def test_fee_rate_includes_venue_fees_and_does_not_assume_discounts(self):
        self.response.json.return_value = {"code": "0", "data": [
            {"instType": "SPOT", "maker": "0.0001", "taker": "-0.001"},
        ]}
        self.assertEqual(await self.okx.fee_rate("BTC/USDT"), Decimal("0.001"))
        self.response.json.return_value = {
            "symbol": "BTCUSDT",
            "standardCommission": {"maker": "0", "taker": "0.001", "buyer": "0", "seller": "0.0001"},
            "specialCommission": {"maker": "0", "taker": "0.002", "buyer": "0.002", "seller": "0"},
            "taxCommission": {"maker": "0", "taker": "0", "buyer": "0", "seller": "0"},
            "discount": {"enabledForAccount": True, "enabledForSymbol": True, "discount": "0.75"},
        }
        self.assertEqual(await self.binance.fee_rate("BTC/USDT"), Decimal("0.005"))

    def test_configured_readers_do_not_substitute_credentials_across_venues(self):
        self.assertNotEqual(self.okx.account, self.binance.account)
        self.assertNotIn("fixture-key", self.okx.account)
        with patch.dict(os.environ, {"BINANCE_READ_KEY": "fixture-key", "BINANCE_READ_SECRET": "fixture-secret"}, clear=True):
            self.assertEqual(set(configured_readers(self.http)), {"binance"})
        with patch.dict(os.environ, {"BINANCE_READ_KEY": "fixture-key"}, clear=True):
            self.assertEqual(configured_readers(self.http), {})

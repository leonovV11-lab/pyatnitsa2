import base64
import hmac
import unittest
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

from live_session_pnl import (
    FillHistoryUnavailable,
    OkxFills,
    QuotePnl,
    calculate_pnl,
    read_okx_fills,
    realized_flows,
)


def fill(bill, stamp, side, quantity, price, fee, fee_currency="USDT", symbol="BTC"):
    return {
        "billId": str(bill), "fillTime": str(stamp * 1000), "instType": "SPOT",
        "instId": f"{symbol}-USDT", "tradeQuoteCcy": "USDT",
        "side": side, "fillSz": quantity, "fillPx": price, "fee": fee, "feeCcy": fee_currency,
    }


class SessionPnlTests(unittest.IsolatedAsyncioTestCase):
    def test_fifo_uses_net_base_fill_and_cash_fees_for_partial_exit(self):
        buy = fill(1, 11, "buy", "1", "100", "-0.01", "BTC")
        sale = fill(2, 12, "sell", "0.495", "120", "-0.4")
        outside = fill(3, 21, "sell", "0.495", "150", "-0.3")
        result = calculate_pnl([outside, sale, buy, buy], start=10, end=20)
        self.assertEqual(result.realized, Decimal(9))
        self.assertEqual(result.open_cost, Decimal(50))
        self.assertEqual(result.closed_fills, 1)
        self.assertEqual(result.excluded, ())

    def test_excludes_inventory_from_before_session_and_third_asset_fees(self):
        fills = [
            fill(1, 9, "buy", "1", "100", "-1"),
            fill(2, 11, "sell", "1", "110", "-1"),
            fill(3, 12, "buy", "2", "10", "-0.01", "OKB", symbol="SOL"),
            fill(4, 13, "buy", "2", "10", "-0.5", symbol="ETH"),
            fill(5, 14, "sell", "2", "11", "0.1", symbol="ETH"),
        ]
        result = calculate_pnl(fills, start=10, end=20)
        self.assertEqual(result.realized, Decimal("1.6"))
        self.assertEqual(result.closed_fills, 1)
        self.assertEqual(result.excluded, ("BTC-USDT", "SOL-USDT"))

    def test_foreign_quote_is_reported_separately_without_usdt_conversion(self):
        fills = [
            {**fill(1, 11, "buy", "2", "6", "-0.1", "EUR", symbol="ETH"),
             "instId": "ETH-EUR", "tradeQuoteCcy": "EUR"},
            {**fill(2, 12, "sell", "2", "7", "-0.1", "EUR", symbol="ETH"),
             "instId": "ETH-EUR", "tradeQuoteCcy": "EUR"},
        ]
        result = calculate_pnl(fills, start=10, end=20)
        self.assertEqual(result.realized, 0)
        self.assertEqual(result.other_quotes, (QuotePnl("EUR", Decimal("1.8"), Decimal(0), 1),))

    def test_realized_flows_use_each_partial_exit_time_and_fee_conversion_as_of_that_fill(self):
        buy = fill(1, 8, "buy", "2", "100", "-0.02", "BNB")
        first = fill(2, 11, "sell", "1", "90", "-0.01", "BNB")
        second = fill(3, 13, "sell", "1", "120", "-0.02", "BNB")
        rates = {
            ("BNB", "USDT", 8): Decimal(100),
            ("BNB", "USDT", 11): Decimal(110),
            ("BNB", "USDT", 13): Decimal(120),
        }
        flows = realized_flows([second, first, buy, first], start=10, end=13, fee_rates=rates)
        self.assertEqual(
            [(flow.stamp, flow.currency, flow.symbol, flow.fill_id, flow.amount) for flow in flows],
            [(11, "USDT", "BTC/USDT", "2", Decimal("-12.1")), (13, "USDT", "BTC/USDT", "3", Decimal("16.6"))],
        )
        self.assertEqual(realized_flows([first, buy, second], end=11, fee_rates=rates), flows[:1])
        with self.assertRaises(FillHistoryUnavailable):
            realized_flows([first, buy, second], end=12, fee_rates={("BNB", "USDT", 8): Decimal(100)})

    async def test_okx_reads_multiple_pages_and_uses_bill_id_cursor(self):
        first = [fill(bill, 11, "buy", "1", "10", "0") for bill in range(101, 1, -1)]
        last = fill(1, 11, "buy", "1", "10", "0")
        request = AsyncMock(side_effect=[first, [last]])
        result = await read_okx_fills(request, start=10)
        self.assertEqual(len(result), 101)
        self.assertEqual(request.await_args_list[0].args[0], {"instType": "SPOT", "begin": "10000", "limit": "100"})
        self.assertEqual(request.await_args_list[1].args[0]["after"], "2")

    async def test_get_signs_only_the_fixed_read_endpoint_without_allowing_redirects(self):
        session = MagicMock()
        response = session.get.return_value.__aenter__.return_value
        response.status = 200
        response.json = AsyncMock(return_value={"code": "0", "data": []})
        client = OkxFills(session, "openapi.okx.com", "fixture-key", "fixture-secret", "fixture-passphrase")
        self.assertEqual(await client._request({"instType": "SPOT"}), [])
        args, kwargs = session.get.call_args
        path = "/api/v5/trade/fills-history?instType=SPOT"
        self.assertEqual(args[0], "https://openapi.okx.com" + path)
        self.assertFalse(kwargs["allow_redirects"])
        headers = kwargs["headers"]
        expected = hmac.digest(b"fixture-secret", f"{headers['OK-ACCESS-TIMESTAMP']}GET{path}".encode(), "sha256")
        self.assertEqual(headers["OK-ACCESS-SIGN"], base64.b64encode(expected).decode())
        response.status = 301
        with self.assertRaises(FillHistoryUnavailable):
            await client._request({"instType": "SPOT"})

    async def test_okx_signs_the_exact_account_path_without_an_empty_query(self):
        session = MagicMock()
        response = session.get.return_value.__aenter__.return_value
        response.status = 200
        response.json = AsyncMock(return_value={"code": "0", "data": []})
        client = OkxFills(session, "openapi.okx.com", "fixture-key", "fixture-secret", "fixture-passphrase")
        for path in ("/api/v5/account/config", "/api/v5/account/balance", "/api/v5/asset/balances"):
            with self.subTest(path=path):
                self.assertEqual(await client._read_private(path, {}), [])
                args, kwargs = session.get.call_args
                headers = kwargs["headers"]
                expected = hmac.digest(
                    b"fixture-secret", f"{headers['OK-ACCESS-TIMESTAMP']}GET{path}".encode(), "sha256",
                )
                self.assertEqual(headers["OK-ACCESS-SIGN"], base64.b64encode(expected).decode())
                self.assertEqual(args[0], "https://openapi.okx.com" + path)
        calls = session.get.call_count
        for path in ("/api/v5/asset/transfer", "/api/v5/asset/withdrawal"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                await client._read_private(path, {})
        self.assertEqual(session.get.call_count, calls)

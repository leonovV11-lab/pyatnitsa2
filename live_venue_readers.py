"""Read spot executions and available cash through allowlisted exchange endpoints."""

import asyncio
import hashlib
import hmac
import math
import os
import re
import time
from collections.abc import Callable
from decimal import Decimal
from urllib.parse import urlencode

import aiohttp

from live_execution_ledger import Fill
from live_session_pnl import FillHistoryUnavailable, OkxFills, _number, read_okx_fills

_ASSET = re.compile(r"[A-Z0-9]{1,24}")
_INSTRUMENT = re.compile(r"[A-Z0-9]{1,24}/[A-Z0-9]{1,24}")
_ID = re.compile(r"[0-9]{1,24}")
_BINANCE_HOST = "api.binance.com"
_BINANCE_FILLS = "/api/v3/myTrades"
_BINANCE_BALANCE = "/api/v3/account"
_BINANCE_PAGE_SIZE = 1000
_PAGE_LIMIT = 10
_COVERAGE_SECONDS = 89 * 86400


def _account(venue: str, host: str, key: str) -> str:
    return hashlib.sha256(f"{venue}\0{host}\0{key}".encode()).hexdigest()


def _inputs(symbol: str, start: float, order: str | None) -> float:
    now = time.time()
    if not _INSTRUMENT.fullmatch(symbol) or len(set(symbol.split("/"))) != 2:
        raise FillHistoryUnavailable("Invalid spot instrument")
    if order is not None and not _ID.fullmatch(order):
        raise FillHistoryUnavailable("Invalid order identity")
    if not math.isfinite(start) or not now - _COVERAGE_SECONDS <= start <= now:
        raise FillHistoryUnavailable("Execution time outside supported window")
    return now


def _identity(value) -> str:
    value = str(value) if type(value) is int else value
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Invalid execution identity")
    return value


def _fill(identity, order, side, quantity, price, fee: Decimal, fee_asset, time_ms, *, quote_quantity=None) -> Fill:
    quantity, price = _number(quantity), _number(price)
    if quantity <= 0 or price <= 0 or side not in {"buy", "sell"}:
        raise ValueError("Invalid execution")
    if fee_asset in (None, "") and not fee:
        fee_asset = ""
    elif not isinstance(fee_asset, str) or not _ASSET.fullmatch(fee_asset):
        raise ValueError("Invalid commission currency")
    stamp = int(_identity(time_ms)) / 1000
    if not 0 < stamp <= time.time() + 2.0:
        raise ValueError("Invalid execution time")
    amount = _number(quote_quantity) if quote_quantity is not None else None
    if amount is not None and amount <= 0:
        raise ValueError("Invalid quote amount")
    return Fill(_identity(identity), _identity(order), side, quantity, price, fee, fee_asset, stamp, amount)


def _collect(rows, decode: Callable[[dict], Fill], *, start: float, order: str | None) -> list[Fill]:
    fills: dict[str, Fill] = {}
    try:
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError("Invalid execution row")
            fill = decode(row)
            if order is not None and fill.order != order:
                raise ValueError("Another order was returned")
            if (old := fills.get(fill.id)) is not None and old != fill:
                raise ValueError("Conflicting execution identity")
            fills[fill.id] = fill
    except (TypeError, ValueError):
        raise FillHistoryUnavailable("Invalid or unexpected exchange execution") from None
    return sorted((fill for fill in fills.values() if fill.stamp >= start), key=lambda row: (row.stamp, int(row.id)))


def _balance_row(rows, asset: str, *, asset_field: str, quantity_field: str) -> tuple[Decimal, dict]:
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise FillHistoryUnavailable("Invalid exchange balances")
    matches = [row for row in rows if row.get(asset_field) == asset]
    if not matches:
        return Decimal(0), {}
    if len(matches) != 1:
        raise FillHistoryUnavailable("Ambiguous exchange balance")
    try:
        quantity = _number(matches[0].get(quantity_field))
        if quantity < 0:
            raise ValueError("Negative balance")
    except ValueError:
        raise FillHistoryUnavailable("Invalid available balance") from None
    return quantity, matches[0]


class OkxVenueReader(OkxFills):
    @property
    def account(self) -> str:
        return _account("okx", self._host, self._key)

    async def read(self, symbol: str, *, start: float, order: str | None = None) -> list[Fill]:
        _inputs(symbol, start, order)
        native_symbol = symbol.replace("/", "-")
        quote_asset = symbol.split("/")[1]

        def decode(row: dict) -> Fill:
            if row.get("instType") != "SPOT" or row.get("instId") != native_symbol:
                raise ValueError("Wrong instrument")
            if row.get("tradeQuoteCcy") not in ("", None, quote_asset):
                raise ValueError("Wrong settlement currency")
            return _fill(
                row.get("billId"), row.get("ordId"), row.get("side"), row.get("fillSz"), row.get("fillPx"),
                _number(row.get("fee")), row.get("feeCcy"), row.get("fillTime"),
            )

        try:
            async with asyncio.timeout(8):
                fills = await read_okx_fills(self._request, start=start, instrument=native_symbol, order=order)
        except TimeoutError:
            raise FillHistoryUnavailable("Execution history request timed out") from None
        return _collect(fills, decode, start=start, order=order)

    async def balance(self, asset: str) -> Decimal:
        if not _ASSET.fullmatch(asset):
            raise FillHistoryUnavailable("Invalid balance currency")
        accounts = await self._read_private("/api/v5/account/balance", {"ccy": asset})
        if not isinstance(accounts, list) or len(accounts) != 1 or not isinstance(accounts[0], dict):
            raise FillHistoryUnavailable("Invalid account balance response")
        available, row = _balance_row(accounts[0].get("details"), asset, asset_field="ccy", quantity_field="availBal")
        try:
            if row.get("liab") not in ("", None) and _number(row["liab"]) != 0:
                raise ValueError("Account has liabilities in this currency")
            if row.get("cashBal") not in ("", None):
                available = min(available, _number(row["cashBal"]))
            if available < 0:
                raise ValueError("Negative balance")
        except ValueError:
            raise FillHistoryUnavailable("Available cash cannot be established") from None
        return available


class BinanceVenueReader:
    def __init__(self, session: aiohttp.ClientSession, key: str, secret: str):
        self._session = session
        self._key = key
        self._secret = secret

    @property
    def account(self) -> str:
        return _account("binance", _BINANCE_HOST, self._key)

    async def _read_private(self, endpoint: str, params: dict[str, int | str]):
        if endpoint not in {_BINANCE_FILLS, _BINANCE_BALANCE}:
            raise ValueError("Unsupported private read endpoint")
        query = urlencode({**params, "recvWindow": 5000, "timestamp": int(time.time() * 1000)})
        signature = hmac.digest(self._secret.encode(), query.encode(), "sha256").hex()
        url = f"https://{_BINANCE_HOST}{endpoint}?{query}&signature={signature}"
        try:
            async with self._session.get(
                url, headers={"X-MBX-APIKEY": self._key}, allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=4),
            ) as response:
                if response.status != 200:
                    raise FillHistoryUnavailable("Exchange rejected account read")
                return await response.json()
        except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
            raise FillHistoryUnavailable("Account read unavailable") from None

    async def read(self, symbol: str, *, start: float, order: str | None = None) -> list[Fill]:
        now = _inputs(symbol, start, order)
        native_symbol = symbol.replace("/", "")

        def decode(row: dict) -> Fill:
            if row.get("symbol") != native_symbol or type(row.get("isBuyer")) is not bool:
                raise ValueError("Wrong instrument or side")
            commission = _number(row.get("commission"))
            if commission < 0:
                raise ValueError("Invalid commission")
            return _fill(
                row.get("id"), row.get("orderId"), "buy" if row["isBuyer"] else "sell", row.get("qty"), row.get("price"),
                -commission, row.get("commissionAsset"), row.get("time"), quote_quantity=row.get("quoteQty"),
            )

        params: dict[str, str | int] = {"symbol": native_symbol, "limit": _BINANCE_PAGE_SIZE}
        if order is None:
            if now - start > 86400:
                raise FillHistoryUnavailable("For this date an exact Binance order identity is required")
            params.update(startTime=int(start * 1000), endTime=int(now * 1000))
        else:
            params["orderId"] = order
            params["fromId"] = 0
        try:
            async with asyncio.timeout(8):
                rows = await self._pages(params, order=order)
        except TimeoutError:
            raise FillHistoryUnavailable("Execution history request timed out") from None
        return _collect(rows, decode, start=start, order=order)

    async def _pages(self, params, *, order: str | None) -> list[dict]:
        rows: list[dict] = []
        for _ in range(_PAGE_LIMIT):
            page = await self._read_private(_BINANCE_FILLS, params)
            if not isinstance(page, list) or len(page) > _BINANCE_PAGE_SIZE:
                raise FillHistoryUnavailable("Invalid Binance executions response")
            if any(not isinstance(row, dict) for row in page):
                raise FillHistoryUnavailable("Invalid Binance execution row")
            try:
                identities = [int(_identity(row.get("id"))) for row in page]
            except ValueError:
                raise FillHistoryUnavailable("Invalid Binance execution cursor") from None
            if len(set(identities)) != len(identities) or any(i < params.get("fromId", 0) for i in identities):
                raise FillHistoryUnavailable("Invalid Binance execution pagination")
            rows.extend(page)
            if len(page) < _BINANCE_PAGE_SIZE:
                return rows
            if order is None:
                raise FillHistoryUnavailable("The Binance time window is full; use an exact order identity")
            params["fromId"] = max(identities) + 1
        raise FillHistoryUnavailable("Binance execution page limit reached")

    async def balance(self, asset: str) -> Decimal:
        if not _ASSET.fullmatch(asset):
            raise FillHistoryUnavailable("Invalid balance currency")
        account = await self._read_private(_BINANCE_BALANCE, {})
        if not isinstance(account, dict):
            raise FillHistoryUnavailable("Invalid account balance response")
        return _balance_row(account.get("balances"), asset, asset_field="asset", quantity_field="free")[0]


VenueReader = OkxVenueReader | BinanceVenueReader


def configured_readers(session: aiohttp.ClientSession) -> dict[str, VenueReader]:
    readers: dict[str, VenueReader] = {}
    if okx := OkxVenueReader.from_environment(session):
        readers["okx"] = okx
    key = os.environ.get("BINANCE_READ_KEY", "").strip()
    secret = os.environ.get("BINANCE_READ_SECRET", "").strip()
    if key and secret:
        readers["binance"] = BinanceVenueReader(session, key, secret)
    return readers

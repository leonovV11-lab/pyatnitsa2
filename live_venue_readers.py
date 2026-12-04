"""Read spot executions and available cash through allowlisted exchange endpoints."""

import asyncio
import hashlib
import hmac
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, localcontext
from urllib.parse import urlencode

import aiohttp

from live_execution_ledger import Fill, OrderLink, OrderState, VerifiedAccount
from live_session_pnl import (
    OKX_FUNDING_BALANCE_PATH,
    FillHistoryUnavailable,
    OkxFills,
    SessionPnl,
    _number,
    read_okx_fills,
)
from market import MarketError, SpotIdentity, spot_identity, valid_asset_code

_ID = re.compile(r"[0-9]{1,24}")
_BINANCE_HOST = "api.binance.com"
_BINANCE_FILLS = "/api/v3/myTrades"
_BINANCE_BALANCE = "/api/v3/account"
_BINANCE_ORDER = "/api/v3/order"
_BINANCE_FEES = "/api/v3/account/commission"
_OKX_ORDER = "/api/v5/trade/order"
_OKX_ACCOUNT = "/api/v5/account/config"
_OKX_BALANCE = "/api/v5/account/balance"
_OKX_FEES = "/api/v5/account/trade-fee"
_BINANCE_PAGE_SIZE = 1000
_PAGE_LIMIT = 10
_COVERAGE_SECONDS = 89 * 86400
_IDENTITY_TTL = 300
_ZERO = Decimal(0)


@dataclass(frozen=True)
class WalletSnapshot:
    available_usdt: Decimal
    holdings: tuple[tuple[str, Decimal], ...]
    available_by_asset: tuple[tuple[str, Decimal], ...] = ()
    funding_holdings: tuple[tuple[str, Decimal], ...] | None = None


class ReadPermissionRequired(FillHistoryUnavailable):
    pass


def _wallet_rows(rows, field: str) -> dict[str, dict]:
    if not isinstance(rows, list):
        raise FillHistoryUnavailable("Invalid exchange balances")
    balances: dict[str, dict] = {}
    for row in rows:
        asset = row.get(field) if isinstance(row, dict) else None
        if not valid_asset_code(asset) or asset in balances:
            raise FillHistoryUnavailable("Invalid or ambiguous exchange asset")
        balances[asset] = row
    return balances


def _account(venue: str, host: str, key: str) -> str:
    return hashlib.sha256(f"{venue}\0{host}\0{key}".encode()).hexdigest()


def _instrument(venue: str, symbol: str, order: str | None = None) -> SpotIdentity:
    if order is not None and not _ID.fullmatch(order):
        raise FillHistoryUnavailable("Invalid order identity")
    try:
        return spot_identity(venue, symbol)
    except MarketError:
        raise FillHistoryUnavailable("Invalid spot instrument") from None


def _history_window(start: float, end: float | None, order: str | None) -> tuple[float, float]:
    now = time.time()
    cutoff = now if end is None else end
    if (not math.isfinite(start) or not math.isfinite(cutoff) or not 0 <= start <= cutoff <= now
            or (order is None and start < now - _COVERAGE_SECONDS) or (order is not None and end is not None)):
        raise FillHistoryUnavailable("Execution time outside supported window")
    return now, cutoff


def _identity(value) -> str:
    value = str(value) if type(value) is int else value
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Invalid execution identity")
    return value


def _verified_identity(venue: str, credential: str, uid) -> VerifiedAccount:
    try:
        uid = _identity(uid)
        if int(uid) <= 0:
            raise ValueError("Invalid account identity")
    except ValueError:
        raise FillHistoryUnavailable("Exchange account identity is unavailable") from None
    digest = hashlib.sha256(f"pyatnitsa2:spot-account:v1\0{venue}\0{uid}".encode()).hexdigest()
    return VerifiedAccount(venue, credential, "uid:" + digest)


def _order_state(order: str, side: object, state: object, quantity, filled, created, *,
                 open_states: frozenset[str], terminal_states: frozenset[str],
                 limit_price) -> OrderState:
    if not isinstance(side, str) or side not in {"buy", "sell"}:
        raise ValueError("Unknown order side")
    if not isinstance(state, str) or state not in open_states | terminal_states:
        raise ValueError("Unknown order status or side")
    total = _number(quantity) if quantity is not None else None
    executed = _number(filled)
    if executed < 0 or (total is not None and (total <= 0 or executed > total)):
        raise ValueError("Invalid order size")
    observed = time.time()
    stamp = int(_identity(created)) / 1000
    if not 0 < stamp <= observed + 2:
        raise ValueError("Invalid order creation time")
    terminal = state in terminal_states
    remaining = _ZERO if terminal else (total - executed if total is not None else None)
    price = None
    if limit_price not in (None, ""):
        try:
            value = _number(limit_price)
            if value > 0:
                price = value
        except ValueError:
            pass
    return OrderState(order, side, remaining, terminal, observed, executed, stamp, price)


def _fill(identity, order, side, quantity, price, fee: Decimal, fee_asset, time_ms, *, quote_quantity=None) -> Fill:
    quantity, price = _number(quantity), _number(price)
    if quantity <= 0 or price <= 0 or side not in {"buy", "sell"}:
        raise ValueError("Invalid execution")
    if fee_asset in (None, "") and not fee:
        fee_asset = ""
    elif not valid_asset_code(fee_asset):
        raise ValueError("Invalid commission currency")
    stamp = int(_identity(time_ms)) / 1000
    if not 0 < stamp <= time.time() + 2.0:
        raise ValueError("Invalid execution time")
    amount = _number(quote_quantity) if quote_quantity is not None else None
    if amount is not None and amount <= 0:
        raise ValueError("Invalid quote amount")
    return Fill(_identity(identity), _identity(order), side, quantity, price, fee, fee_asset, stamp, amount)


def _collect(rows, decode: Callable[[dict], Fill], *, start: float, end: float | None,
             order: str | None) -> list[Fill]:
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
    return sorted((fill for fill in fills.values() if fill.stamp >= start and (end is None or fill.stamp <= end)),
                  key=lambda row: (row.stamp, int(row.id)))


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
    _verified: tuple[float, VerifiedAccount] | None = None

    @property
    def account(self) -> str:
        return _account("okx", self._host, self._key)

    async def read(self, symbol: str, *, start: float, order: str | None = None,
                   end: float | None = None) -> list[Fill]:
        identity = _instrument("okx", symbol, order)
        now, _ = _history_window(start, end, order)

        def decode(row: dict) -> Fill:
            if row.get("instType") != "SPOT" or row.get("instId") != identity.native_id:
                raise ValueError("Wrong instrument")
            if row.get("tradeQuoteCcy") not in ("", None, identity.quote):
                raise ValueError("Wrong settlement currency")
            return _fill(
                row.get("billId"), row.get("ordId"), row.get("side"), row.get("fillSz"), row.get("fillPx"),
                _number(row.get("fee")), row.get("feeCcy"), row.get("fillTime"),
            )

        try:
            async with asyncio.timeout(8):
                # Exact historical orders may have new executions even when the original timestamp predates retention.
                history_start = max(start, now - _COVERAGE_SECONDS)
                fills = await read_okx_fills(
                    self._request, start=history_start, end=end, instrument=identity.native_id, order=order,
                )
        except TimeoutError:
            raise FillHistoryUnavailable("Execution history request timed out") from None
        return _collect(fills, decode, start=history_start, end=end, order=order)

    async def read_link(self, link: OrderLink, *, start: float | None = None,
                        incremental: bool = True) -> list[Fill]:
        boundary = max(link.start or 0.0, start or 0.0)
        if link.venue != "okx":
            raise FillHistoryUnavailable("Execution link uses another venue")
        if incremental and link.latest_fill_at is not None:
            boundary = max(boundary, link.latest_fill_at)
        return await self.read(link.symbol, start=boundary, order=link.order)

    async def order_state(self, symbol: str, order: str) -> OrderState:
        identity = _instrument("okx", symbol, order)
        native = identity.native_id
        rows = await self._read_private(_OKX_ORDER, {"instId": native, "ordId": order})
        try:
            if not isinstance(rows, list) or len(rows) != 1 or not isinstance(row := rows[0], dict):
                raise ValueError("Invalid order details")
            if row.get("instType") != "SPOT" or row.get("instId") != native or _identity(row.get("ordId")) != order:
                raise ValueError("Unexpected order details")
            if row.get("tradeQuoteCcy") not in (None, "", identity.quote):
                raise ValueError("Unexpected settlement currency")
            native_type = row.get("ordType")
            quantity = row.get("sz")
            if native_type == "market":
                target = row.get("tgtCcy") or ("quote_ccy" if row.get("side") == "buy" else "base_ccy")
                if target not in {"base_ccy", "quote_ccy"}:
                    raise ValueError("Unknown size currency")
                if target == "quote_ccy":
                    quantity = None
            if quantity is None and native_type != "market":
                raise ValueError("Missing order size")
            return _order_state(
                order, row.get("side"), row.get("state"), quantity, row.get("accFillSz"), row.get("cTime"),
                open_states=frozenset({"live", "partially_filled"}),
                terminal_states=frozenset({"filled", "canceled", "mmp_canceled"}),
                limit_price=row.get("px") if native_type in ("limit", "post_only", "fok", "ioc", "rpi") else None,
            )
        except (TypeError, ValueError):
            raise FillHistoryUnavailable("Invalid or unexpected exchange order") from None

    async def verified_account(self) -> VerifiedAccount:
        if self._verified is not None and time.monotonic() - self._verified[0] < _IDENTITY_TTL:
            return self._verified[1]
        rows = await self._read_private(_OKX_ACCOUNT, {})
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(row := rows[0], dict):
            raise FillHistoryUnavailable("Exchange account identity is unavailable")
        permissions = row.get("perm")
        if not isinstance(permissions, str) or [item.strip() for item in permissions.split(",")] != ["read_only"]:
            raise ReadPermissionRequired("OKX key must have only Read permission")
        identity = _verified_identity("okx", self.account, row.get("uid"))
        self._verified = (time.monotonic(), identity)
        return identity

    async def fee_rate(self, symbol: str) -> Decimal:
        native = _instrument("okx", symbol).native_id
        rows = await self._read_private(_OKX_FEES, {"instType": "SPOT", "instId": native})
        try:
            if not isinstance(rows, list) or len(rows) != 1 or not isinstance(row := rows[0], dict):
                raise ValueError("Invalid fee rates")
            if row.get("instType") != "SPOT" or row.get("instId") not in (None, "", native):
                raise ValueError("Unexpected fee rates")
            return max(_ZERO, -_number(row.get("maker")), -_number(row.get("taker")))
        except (TypeError, ValueError):
            raise FillHistoryUnavailable("Spot fee rates are unavailable") from None

    async def balance(self, asset: str) -> Decimal:
        if not valid_asset_code(asset):
            raise FillHistoryUnavailable("Invalid balance currency")
        accounts = await self._read_private(_OKX_BALANCE, {"ccy": asset})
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


    async def report(self, *, start: float, end: float) -> SessionPnl:
        await self.verified_account()
        return await super().report(start=start, end=end)

    async def _funding_holdings(self) -> tuple[tuple[str, Decimal], ...] | None:
        try:
            rows = _wallet_rows(await self._read_private(OKX_FUNDING_BALANCE_PATH, {}), "ccy")
            holdings = []
            for asset, row in sorted(rows.items()):
                balance = _number(row.get("bal"))
                if balance < 0:
                    return None
                if balance > 0:
                    holdings.append((asset, balance))
            return tuple(holdings)
        except (FillHistoryUnavailable, TimeoutError, ValueError):
            return None

    async def wallet(self, *, include_funding: bool = True) -> WalletSnapshot:
        await self.verified_account()
        if include_funding:
            accounts, funding = await asyncio.gather(
                self._read_private(_OKX_BALANCE, {}), self._funding_holdings(),
            )
        else:
            accounts, funding = await self._read_private(_OKX_BALANCE, {}), None
        if not isinstance(accounts, list) or len(accounts) != 1 or not isinstance(accounts[0], dict):
            raise FillHistoryUnavailable("Invalid account balance response")
        rows = _wallet_rows(accounts[0].get("details"), "ccy")
        holdings = []
        available: dict[str, Decimal] = {}
        try:
            for asset, row in sorted(rows.items()):
                cash = _number(row.get("cashBal"))
                if cash <= 0:
                    continue
                holdings.append((asset, cash))
                liability = row.get("liab")
                free = row.get("availBal")
                if (liability in (None, "") or _number(liability) == 0) and free not in (None, ""):
                    amount = min(cash, _number(free))
                    if amount > 0:
                        available[asset] = amount
        except ValueError:
            raise FillHistoryUnavailable("Invalid trading wallet balance") from None
        return WalletSnapshot(
            available.get("USDT", _ZERO), tuple(holdings), tuple(available.items()), funding_holdings=funding,
        )


class BinanceVenueReader:
    def __init__(self, session: aiohttp.ClientSession, key: str, secret: str):
        self._session = session
        self._key = key
        self._secret = secret
        self._verified: tuple[float, VerifiedAccount] | None = None

    @property
    def account(self) -> str:
        return _account("binance", _BINANCE_HOST, self._key)

    async def _read_private(self, endpoint: str, params: dict[str, int | str]):
        if endpoint not in {_BINANCE_FILLS, _BINANCE_BALANCE, _BINANCE_ORDER, _BINANCE_FEES}:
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

    async def read(self, symbol: str, *, start: float, order: str | None = None,
                   end: float | None = None, from_id: str | None = None) -> list[Fill]:
        native_symbol = _instrument("binance", symbol, order).native_id
        _, cutoff = _history_window(start, end, order)
        if from_id is not None and (order is None or not _ID.fullmatch(from_id)):
            raise FillHistoryUnavailable("Invalid execution cursor")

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
            if cutoff - start > 86400:
                raise FillHistoryUnavailable("Binance execution windows cannot exceed 24 hours")
            params.update(startTime=int(start * 1000), endTime=int(cutoff * 1000))
        else:
            params["orderId"] = order
            params["fromId"] = int(from_id) if from_id is not None else 0
        try:
            async with asyncio.timeout(8):
                rows = await self._pages(params, order=order)
        except TimeoutError:
            raise FillHistoryUnavailable("Execution history request timed out") from None
        return _collect(rows, decode, start=start, end=cutoff if order is None else None, order=order)

    async def read_link(self, link: OrderLink, *, start: float | None = None,
                        incremental: bool = True) -> list[Fill]:
        if link.venue != "binance":
            raise FillHistoryUnavailable("Execution link uses another venue")
        return await self.read(
            link.symbol, start=max(link.start or 0.0, start or 0.0), order=link.order,
            from_id=link.latest_fill_id if incremental else None,
        )

    async def order_state(self, symbol: str, order: str) -> OrderState:
        native = _instrument("binance", symbol, order).native_id
        row = await self._read_private(_BINANCE_ORDER, {"symbol": native, "orderId": order})
        try:
            if not isinstance(row, dict) or row.get("symbol") != native or _identity(row.get("orderId")) != order:
                raise ValueError("Unexpected order details")
            raw_side = row.get("side")
            if raw_side not in {"BUY", "SELL"}:
                raise ValueError("Unexpected order side")
            quantity = row.get("origQty")
            if _number(quantity) == 0 and _number(row.get("origQuoteOrderQty")) > 0:
                quantity = None
            return _order_state(
                order, raw_side.lower(), row.get("status"), quantity, row.get("executedQty"), row.get("time"),
                open_states=frozenset({"NEW", "PARTIALLY_FILLED", "PENDING_NEW", "PENDING_CANCEL"}),
                terminal_states=frozenset({"FILLED", "CANCELED", "REJECTED", "EXPIRED", "EXPIRED_IN_MATCH"}),
                limit_price=row.get("price") if row.get("type") in (
                    "LIMIT", "LIMIT_MAKER", "STOP_LOSS_LIMIT", "TAKE_PROFIT_LIMIT",
                ) else None,
            )
        except (TypeError, ValueError):
            raise FillHistoryUnavailable("Invalid or unexpected exchange order") from None

    async def verified_account(self) -> VerifiedAccount:
        if self._verified is not None and time.monotonic() - self._verified[0] < _IDENTITY_TTL:
            return self._verified[1]
        row = await self._read_private(_BINANCE_BALANCE, {"omitZeroBalances": "true"})
        if not isinstance(row, dict):
            raise FillHistoryUnavailable("Exchange account identity is unavailable")
        identity = _verified_identity("binance", self.account, row.get("uid"))
        self._verified = (time.monotonic(), identity)
        return identity

    async def fee_rate(self, symbol: str) -> Decimal:
        native = _instrument("binance", symbol).native_id
        row = await self._read_private(_BINANCE_FEES, {"symbol": native})
        try:
            if not isinstance(row, dict) or row.get("symbol") != native:
                raise ValueError("Unexpected fee rates")
            groups = [row.get(f"{name}Commission") for name in ("standard", "special", "tax")]
            if not all(isinstance(group, dict) for group in groups):
                raise ValueError("Incomplete fee rates")
            totals = {}
            for role in ("maker", "taker", "buyer", "seller"):
                amounts = [_number(group.get(role)) for group in groups if isinstance(group, dict)]
                if any(amount < 0 for amount in amounts):
                    raise ValueError("Unexpected negative fee rate")
                totals[role] = sum(amounts, _ZERO)
            return max(totals["maker"], totals["taker"]) + max(totals["buyer"], totals["seller"])
        except (TypeError, ValueError):
            raise FillHistoryUnavailable("Spot fee rates are unavailable") from None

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
        if not valid_asset_code(asset):
            raise FillHistoryUnavailable("Invalid balance currency")
        account = await self._read_private(_BINANCE_BALANCE, {})
        if not isinstance(account, dict):
            raise FillHistoryUnavailable("Invalid account balance response")
        return _balance_row(account.get("balances"), asset, asset_field="asset", quantity_field="free")[0]


    async def wallet(self, *, include_funding: bool = True) -> WalletSnapshot:
        account = await self._read_private(_BINANCE_BALANCE, {})
        if not isinstance(account, dict):
            raise FillHistoryUnavailable("Invalid account balance response")
        rows = _wallet_rows(account.get("balances"), "asset")
        holdings = []
        available: dict[str, Decimal] = {}
        with localcontext() as context:
            context.prec = 56
            try:
                for asset, row in sorted(rows.items()):
                    free, locked = _number(row.get("free")), _number(row.get("locked"))
                    if min(free, locked) < 0:
                        raise ValueError("Negative balance")
                    if free + locked > 0:
                        holdings.append((asset, free + locked))
                    if free > 0:
                        available[asset] = free
            except ValueError:
                raise FillHistoryUnavailable("Invalid spot wallet balance") from None
        return WalletSnapshot(available.get("USDT", _ZERO), tuple(holdings), tuple(available.items()))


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

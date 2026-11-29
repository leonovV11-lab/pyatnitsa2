"""Read completed OKX fills and match session spot executions in USDT."""

import asyncio
import base64
import hmac
import os
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation, localcontext
from urllib.parse import urlencode

import aiohttp

_PATH = "/api/v5/trade/fills-history"
_BALANCE_PATH = "/api/v5/account/balance"
_HOSTS = {"openapi.okx.com", "eea.okx.com", "us.okx.com"}
_PAGE_SIZE = 100
_MAX_PAGES = 10
_ZERO = Decimal(0)


class FillHistoryUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class QuotePnl:
    currency: str
    realized: Decimal
    open_cost: Decimal
    closed_fills: int


@dataclass(frozen=True)
class SessionPnl:
    realized: Decimal
    open_cost: Decimal
    closed_fills: int
    excluded: tuple[str, ...]
    other_quotes: tuple[QuotePnl, ...] = ()


def _number(value) -> Decimal:
    if not isinstance(value, str) or not re.fullmatch(r"-?[0-9]{1,30}(?:\.[0-9]{1,24})?", value):
        raise ValueError("Invalid fill value")
    return Decimal(value)


def _bill_id(row) -> int:
    value = row.get("billId")
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,24}", value):
        raise FillHistoryUnavailable("Missing bill identity")
    return int(value)


def _match_pair(base, quote, rows):
    lots = deque()
    realized, closed_fills = _ZERO, 0
    for row in rows:
        qty, price, fee = (_number(row.get(field)) for field in ("fillSz", "fillPx", "fee"))
        side, currency = row.get("side"), row.get("feeCcy")
        if qty <= 0 or price <= 0 or (fee and currency not in {base, quote}):
            raise ValueError("Unpriced fee or invalid fill")
        amount = _number(row["fillQuoteQty"]) if "fillQuoteQty" in row else qty * price
        if amount <= 0:
            raise ValueError("Invalid execution notional")
        base_fee = fee if currency == base else _ZERO
        quote_fee = fee if currency == quote else _ZERO
        if side == "buy":
            quantity, cost = qty + base_fee, amount - quote_fee
            if quantity <= 0 or cost <= 0:
                raise ValueError("Invalid buy net settlement")
            lots.append((quantity, cost))
        elif side == "sell":
            remaining, proceeds = qty - base_fee, amount + quote_fee
            if remaining <= 0 or proceeds <= 0:
                raise ValueError("Invalid sell net settlement")
            while remaining > 0:
                if not lots:
                    raise ValueError("Buy outside session or missing fill")
                quantity, cost = lots.popleft()
                consumed = min(quantity, remaining)
                basis = cost if consumed == quantity else cost * consumed / quantity
                remaining -= consumed
                proceeds -= basis
                if consumed < quantity:
                    lots.appendleft((quantity - consumed, cost - basis))
            realized += proceeds
            closed_fills += 1
        else:
            raise ValueError("Unsupported fill side")
    return realized, sum((cost for _, cost in lots), _ZERO), closed_fills


def calculate_pnl(rows, *, start: float, end: float) -> SessionPnl:
    """Compute FIFO PnL in each quote currency from in-window spot fills."""
    by_bill = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("instType") != "SPOT":
            raise FillHistoryUnavailable("Invalid spot fill")
        instrument = row.get("instId")
        if not isinstance(instrument, str) or not re.fullmatch(r"[A-Z0-9]{1,24}-[A-Z0-9]{1,24}", instrument):
            raise FillHistoryUnavailable("Missing spot instrument")
        raw_time = row.get("fillTime")
        if not isinstance(raw_time, str) or not re.fullmatch(r"[0-9]{1,16}", raw_time):
            raise FillHistoryUnavailable("Missing execution timestamp")
        stamp = int(raw_time)
        if not start <= stamp / 1000 <= end:
            continue
        bill = _bill_id(row)
        previous = by_bill.get(bill)
        if previous is not None and previous[1] != row:
            raise FillHistoryUnavailable("Conflicting fill identifiers")
        by_bill[bill] = (stamp, row)

    by_instrument = defaultdict(list)
    for _, (_, row) in sorted(by_bill.items(), key=lambda item: (item[1][0], item[0])):
        by_instrument[row["instId"]].append(row)

    totals = {}
    excluded = []
    with localcontext() as ctx:
        ctx.prec = 60
        for instrument, fills in sorted(by_instrument.items()):
            base, quote = instrument.split("-")
            try:
                if base == quote or any(row.get("tradeQuoteCcy") not in (None, "", quote) for row in fills):
                    raise ValueError("Ambiguous quote currency")
                pnl, cost, closed = _match_pair(base, quote, fills)
            except (ValueError, InvalidOperation):
                excluded.append(instrument)
                continue
            previous = totals.get(quote, QuotePnl(quote, _ZERO, _ZERO, 0))
            totals[quote] = QuotePnl(quote, previous.realized + pnl, previous.open_cost + cost,
                                     previous.closed_fills + closed)
    usdt = totals.pop("USDT", QuotePnl("USDT", _ZERO, _ZERO, 0))
    return SessionPnl(usdt.realized, usdt.open_cost, usdt.closed_fills, tuple(excluded),
                      tuple(totals[currency] for currency in sorted(totals)))


async def read_okx_fills(request, *, start: float, instrument: str | None = None, order: str | None = None) -> list[dict]:
    params = {"instType": "SPOT", "begin": str(int(start * 1000)), "limit": str(_PAGE_SIZE)}
    if instrument is not None:
        params["instId"] = instrument
    if order is not None:
        params["ordId"] = order
    rows = []
    for _ in range(_MAX_PAGES):
        page = await request(params.copy())
        if not isinstance(page, list) or len(page) > _PAGE_SIZE or not all(isinstance(row, dict) for row in page):
            raise FillHistoryUnavailable("Invalid fill history page")
        rows.extend(page)
        if len(page) < _PAGE_SIZE:
            return rows
        next_bill = _bill_id(page[-1])
        if "after" in params and next_bill >= int(params["after"]):
            raise FillHistoryUnavailable("Fill history cursor did not advance")
        params["after"] = str(next_bill)
    raise FillHistoryUnavailable("Fill history page limit reached")


class OkxFills:
    """Use signed GET requests to the fixed OKX spot-history endpoint."""

    def __init__(self, session: aiohttp.ClientSession, host: str, key: str, secret: str, passphrase: str):
        if host not in _HOSTS:
            raise ValueError("Invalid OKX host")
        self._session = session
        self._host = host
        self._key = key
        self._secret = secret
        self._passphrase = passphrase

    @classmethod
    def from_environment(cls, session: aiohttp.ClientSession):
        key = os.environ.get("OKX_READ_KEY", "").strip()
        secret = os.environ.get("OKX_READ_SECRET", "").strip()
        passphrase = os.environ.get("OKX_READ_PASSPHRASE", "").strip()
        host = os.environ.get("OKX_READ_HOST", "openapi.okx.com").strip().lower()
        return cls(session, host, key, secret, passphrase) if key and secret and passphrase and host in _HOSTS else None

    async def _request(self, params):
        return await self._read_private(_PATH, params)

    async def _read_private(self, endpoint, params):
        if endpoint not in {_PATH, _BALANCE_PATH}:
            raise ValueError("Unsupported private read endpoint")
        path = f"{endpoint}?{urlencode(params)}"
        stamp = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        signature = hmac.digest(self._secret.encode(), f"{stamp}GET{path}".encode(), "sha256")
        headers = {
            "OK-ACCESS-KEY": self._key,
            "OK-ACCESS-SIGN": base64.b64encode(signature).decode("ascii"),
            "OK-ACCESS-TIMESTAMP": stamp,
            "OK-ACCESS-PASSPHRASE": self._passphrase,
        }
        try:
            async with self._session.get(
                f"https://{self._host}{path}", headers=headers, allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=4),
            ) as response:
                if response.status != 200:
                    raise FillHistoryUnavailable("Fill history request failed")
                body = await response.json()
        except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
            raise FillHistoryUnavailable("Fill history unavailable") from None
        if not isinstance(body, dict) or body.get("code") != "0":
            raise FillHistoryUnavailable("Exchange rejected fill history request")
        return body.get("data")

    async def report(self, *, start: float, end: float) -> SessionPnl:
        if start < datetime.now(UTC).timestamp() - 89 * 86400:
            raise FillHistoryUnavailable("Session starts outside fill coverage")
        try:
            async with asyncio.timeout(8):
                rows = await read_okx_fills(self._request, start=start)
        except TimeoutError:
            raise FillHistoryUnavailable("Fill history retrieval timed out") from None
        return calculate_pnl(rows, start=start, end=end)

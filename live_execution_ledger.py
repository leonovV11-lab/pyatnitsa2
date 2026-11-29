"""Persist owner-confirmed associations between signals and actual spot fills."""

import json
import math
import re
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from sqlite3 import Connection

from live_session_pnl import calculate_pnl

_ZERO = Decimal(0)
MAX_OPEN_POSITIONS = 16
_INSTRUMENT = re.compile(r"[A-Z0-9]{1,24}/[A-Z0-9]{1,24}")
_IDENTITY = re.compile(r"[0-9]{1,24}")


class PositionError(ValueError):
    pass


@dataclass(frozen=True)
class Fill:
    id: str
    order: str
    side: str
    quantity: Decimal
    price: Decimal
    fee: Decimal
    fee_currency: str
    stamp: float
    quote_amount: Decimal | None = None

    def record(self, symbol: str) -> dict:
        record = {
            "billId": self.id, "ordId": self.order, "instType": "SPOT", "instId": symbol.replace("/", "-"),
            "fillTime": str(round(self.stamp * 1000)), "side": self.side,
            "fillSz": format(self.quantity, "f"), "fillPx": format(self.price, "f"),
            "fee": format(self.fee, "f"), "feeCcy": self.fee_currency,
        }
        if self.quote_amount is not None:
            record["fillQuoteQty"] = format(self.quote_amount, "f")
        return record

    @classmethod
    def from_record(cls, record: dict):
        return cls(record["billId"], record["ordId"], record["side"], Decimal(record["fillSz"]),
                   Decimal(record["fillPx"]), Decimal(record["fee"]), record["feeCcy"],
                   int(record["fillTime"]) / 1000,
                   Decimal(record["fillQuoteQty"]) if "fillQuoteQty" in record else None)


@dataclass(frozen=True)
class Position:
    signal: str
    session: int
    venue: str
    symbol: str
    account: str
    quantity: Decimal
    entry_price: Decimal
    open_cost: Decimal | None
    realized: Decimal | None
    closed_at: float | None
    fees: tuple[tuple[str, Decimal], ...]


def _position(signal, session, venue, symbol, account, records) -> Position:
    base, quote = symbol.split("/")
    ordered = sorted((Fill.from_record(row) for row in records), key=lambda fill: (fill.stamp, int(fill.id)))
    size, bought, paid = _ZERO, _ZERO, _ZERO
    fees: dict[str, Decimal] = {}
    for fill in ordered:
        base_fee = fill.fee if fill.fee_currency == base else _ZERO
        quote_fee = fill.fee if fill.fee_currency == quote else _ZERO
        if fill.fee:
            fees[fill.fee_currency] = fees.get(fill.fee_currency, _ZERO) - fill.fee
        if fill.side == "buy":
            net = fill.quantity + base_fee
            if net <= 0:
                raise PositionError("Объём покупки после комиссии должен быть положительным.")
            size += net
            bought += net
            paid += (fill.quote_amount if fill.quote_amount is not None else fill.quantity * fill.price) - quote_fee
        else:
            sold = fill.quantity - base_fee
            if sold <= 0 or sold > size:
                raise PositionError("Продажа превышает подтверждённый остаток.")
            size -= sold
    pnl = calculate_pnl(records, start=0, end=ordered[-1].stamp)
    total = pnl if quote == "USDT" else next((row for row in pnl.other_quotes if row.currency == quote), None)
    closed = ordered[-1].stamp if not size else None
    return Position(signal, session, venue, symbol, account, size, paid / bought,
                    total.open_cost if total is not None and not pnl.excluded else None,
                    total.realized if total is not None and not pnl.excluded else None, closed, tuple(sorted(fees.items())))


class ExecutionLedger:
    def __init__(self, connect: Callable[[], Connection]):
        self.connect = connect
        with closing(connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS signal_positions (
                    route TEXT NOT NULL, signal TEXT NOT NULL, session INTEGER NOT NULL,
                    venue TEXT NOT NULL, symbol TEXT NOT NULL, account TEXT NOT NULL,
                    closed_at REAL, PRIMARY KEY(route, signal)
                );
                CREATE INDEX IF NOT EXISTS signal_positions_open ON signal_positions(route, closed_at);
                CREATE TABLE IF NOT EXISTS signal_order_links (
                    venue TEXT NOT NULL, symbol TEXT NOT NULL, account TEXT NOT NULL,
                    order_id TEXT NOT NULL, route TEXT NOT NULL, signal TEXT NOT NULL,
                    side TEXT NOT NULL, fills TEXT NOT NULL,
                    PRIMARY KEY(venue, symbol, account, order_id)
                );
                CREATE INDEX IF NOT EXISTS signal_order_links_signal ON signal_order_links(route, signal);
            """)

    @staticmethod
    def _records(db: Connection, route: str, signal: str) -> list[dict]:
        return [row for entry in db.execute(
            "SELECT fills FROM signal_order_links WHERE route=? AND signal=?", (route, signal),
        ) for row in json.loads(entry["fills"])]

    def _position(self, db: Connection, row) -> Position:
        return _position(row["signal"], row["session"], row["venue"], row["symbol"], row["account"],
                         self._records(db, row["route"], row["signal"]))

    def get(self, route: str, signal: str) -> Position | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM signal_positions WHERE route=? AND signal=?", (route, signal)).fetchone()
            return self._position(db, row) if row is not None else None

    def positions(self, route: str, *, venue: str | None = None, session: int | None = None) -> list[Position]:
        with closing(self.connect()) as db:
            rows = db.execute("""
                SELECT * FROM signal_positions WHERE route=?
                AND (? IS NULL OR venue=?) AND (? IS NULL OR session=?)
            """, (route, venue, venue, session, session))
            return [self._position(db, row) for row in rows]

    def open_positions(self, route: str) -> list[Position]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT * FROM signal_positions WHERE route=? AND closed_at IS NULL", (route,))
            return [self._position(db, row) for row in rows]

    def orders(self, route: str, signal: str) -> list[tuple[str, str]]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT order_id,side FROM signal_order_links WHERE route=? AND signal=?", (route, signal))
            return [(row["order_id"], row["side"]) for row in rows]

    def bind(self, route: str, signal: str, session: int, venue: str, symbol: str, account: str,
             side: str, fills: Sequence[Fill]) -> Position:
        if not fills or side not in {"buy", "sell"} or not _INSTRUMENT.fullmatch(symbol):
            raise PositionError("Подтверждённые исполнения не найдены.")
        order = fills[0].order
        if not _IDENTITY.fullmatch(order) or any(
            fill.order != order or fill.side != side or not _IDENTITY.fullmatch(fill.id)
            or not math.isfinite(fill.stamp) or fill.stamp <= 0
            or any(not value.is_finite() for value in (fill.quantity, fill.price, fill.fee))
            or fill.quantity <= 0 or fill.price <= 0
            or (fill.quote_amount is not None and (not fill.quote_amount.is_finite() or fill.quote_amount <= 0))
            for fill in fills
        ):
            raise PositionError("Данные исполнения ордера неполные.")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            position = db.execute(
                "SELECT * FROM signal_positions WHERE route=? AND signal=?", (route, signal),
            ).fetchone()
            existing = db.execute("""
                SELECT route,signal,side,fills FROM signal_order_links
                WHERE venue=? AND symbol=? AND account=? AND order_id=?
            """, (venue, symbol, account, order)).fetchone()
            if existing is not None and (existing["route"], existing["signal"], existing["side"]) != (route, signal, side):
                raise PositionError("Этот ордер уже связан с другой карточкой.")
            if position is None:
                active = db.execute(
                    "SELECT COUNT(*) FROM signal_positions WHERE route=? AND closed_at IS NULL", (route,),
                ).fetchone()[0]
                if side != "buy" or active >= MAX_OPEN_POSITIONS:
                    raise PositionError("Сначала привяжи покупку. Одновременно можно вести до 16 открытых позиций.")
                db.execute("""
                    INSERT INTO signal_positions(route,signal,session,venue,symbol,account) VALUES(?,?,?,?,?,?)
                """, (route, signal, session, venue, symbol, account))
            elif (position["venue"], position["symbol"], position["account"]) != (venue, symbol, account):
                raise PositionError("Аккаунт или рынок ордера не совпадает с карточкой.")
            elif side == "buy" and existing is None:
                raise PositionError("У карточки уже есть ордер покупки.")

            records = {row["billId"]: row for row in json.loads(existing["fills"])} if existing is not None else {}
            for fill in fills:
                record = fill.record(symbol)
                if records.setdefault(fill.id, record) != record:
                    raise PositionError("Биржа изменила ранее учтённое исполнение.")
            db.execute("""
                INSERT INTO signal_order_links(venue,symbol,account,order_id,route,signal,side,fills)
                VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(venue,symbol,account,order_id) DO UPDATE SET fills=excluded.fills
            """, (venue, symbol, account, order, route, signal, side, json.dumps(list(records.values()))))
            updated = _position(signal, session, venue, symbol, account, self._records(db, route, signal))
            db.execute("UPDATE signal_positions SET closed_at=? WHERE route=? AND signal=?",
                       (updated.closed_at, route, signal))
            return updated

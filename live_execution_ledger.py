"""Persist owner-confirmed associations between signals and actual spot fills."""

import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from sqlite3 import Connection, Row
from typing import TYPE_CHECKING

from live_session_pnl import RealizedFlow, calculate_pnl
from market import MarketError, spot_identity

if TYPE_CHECKING:
    from live_fx import HistoricalRate

_ZERO = Decimal(0)
MAX_OPEN_POSITIONS = 16
EXECUTION_SYNC_MAX_AGE = 90
_IDENTITY = re.compile(r"[0-9]{1,24}")
_STABLE_ACCOUNT = re.compile(r"uid:[a-f0-9]{64}")


def execution_sync_is_fresh(observed_at: float | None, *, as_of: float) -> bool:
    return observed_at is not None and 0 <= as_of - observed_at <= EXECUTION_SYNC_MAX_AGE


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


@dataclass(frozen=True)
class OrderState:
    order: str
    side: str
    remaining: Decimal | None
    terminal: bool
    observed_at: float
    executed: Decimal | None = None
    created_at: float | None = None
    limit_price: Decimal | None = None


@dataclass(frozen=True)
class OrderLink:
    route: str
    signal: str
    session: int
    venue: str
    symbol: str
    account: str
    order: str
    side: str
    start: float | None
    latest_fill_at: float | None
    remaining: Decimal | None
    terminal: bool | None
    observed_at: float | None
    executed: Decimal | None
    reconciled: bool
    latest_fill_id: str | None = None
    recorded_quantity: Decimal = _ZERO
    limit_price: Decimal | None = None


@dataclass(frozen=True)
class VerifiedAccount:
    venue: str
    credential: str
    stable: str


@dataclass(frozen=True)
class MissingFee:
    fill_id: str
    asset: str
    currency: str
    stamp: float


@dataclass(frozen=True)
class PositionValuation:
    currency: str
    open_cost: Decimal | None
    realized: Decimal | None
    flows: tuple[RealizedFlow, ...]
    missing_fees: tuple[MissingFee, ...]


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
                CREATE TABLE IF NOT EXISTS verified_execution_accounts (
                    venue TEXT NOT NULL, credential TEXT NOT NULL, stable TEXT NOT NULL,
                    PRIMARY KEY(venue, credential)
                );
                CREATE TABLE IF NOT EXISTS signal_fill_fee_rates (
                    route TEXT NOT NULL, signal TEXT NOT NULL, fill_id TEXT NOT NULL,
                    rate TEXT NOT NULL, source_at REAL NOT NULL, source_legs TEXT NOT NULL,
                    PRIMARY KEY(route, signal, fill_id)
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(signal_order_links)")}
            for column, declaration in (
                ("bound_from", "REAL"), ("latest_fill_at", "REAL"), ("remaining", "TEXT"),
                ("terminal", "INTEGER"), ("order_observed_at", "REAL"), ("executed", "TEXT"),
                ("reconciled", "INTEGER NOT NULL DEFAULT 0"), ("latest_fill_id", "TEXT"),
                ("recorded_quantity", "TEXT"), ("limit_price", "TEXT"),
            ):
                if column not in columns:
                    db.execute(f"ALTER TABLE signal_order_links ADD COLUMN {column} {declaration}")

    @staticmethod
    def _records(db: Connection, route: str, signal: str) -> list[dict]:
        return [row for entry in db.execute(
            "SELECT fills FROM signal_order_links WHERE route=? AND signal=?", (route, signal),
        ) for row in json.loads(entry["fills"])]

    def records(self, route: str, signal: str, *, db: Connection | None = None) -> list[dict]:
        if db is not None:
            return self._records(db, route, signal)
        with closing(self.connect()) as connection:
            return self._records(connection, route, signal)

    def valuation(self, route: str, position: Position, *, db: Connection | None = None,
                  end: float | None = None) -> PositionValuation:
        """Value recorded lots and dated sales with historically observed fee conversions."""
        if db is None:
            with closing(self.connect()) as connection, connection:
                connection.execute("BEGIN")
                return self.valuation(route, position, db=connection, end=end)
        base, quote = position.symbol.split("/")
        records = self.records(route, position.signal, db=db)
        cutoff = end if end is not None else max((int(row["fillTime"]) / 1000 for row in records), default=0)
        stored = {
            row["fill_id"]: Decimal(row["rate"]) for row in db.execute(
                "SELECT fill_id,rate FROM signal_fill_fee_rates WHERE route=? AND signal=?", (route, position.signal),
            )
        }
        rates = {}
        missing = []
        for row in records:
            fill = Fill.from_record(row)
            if fill.stamp > cutoff or not fill.fee or fill.fee_currency in (base, quote):
                continue
            if (rate := stored.get(fill.id)) is None:
                missing.append(MissingFee(fill.id, fill.fee_currency, quote, fill.stamp))
            else:
                rates[(fill.fee_currency, quote, fill.stamp)] = rate
        if missing:
            return PositionValuation(quote, None, None, (), tuple(missing))
        pnl = calculate_pnl(records, start=0, end=cutoff, fee_rates=rates)
        if pnl.excluded:
            return PositionValuation(quote, None, None, (), ())
        total = pnl if quote == "USDT" else next((row for row in pnl.other_quotes if row.currency == quote), None)
        return PositionValuation(quote, total.open_cost if total else _ZERO, total.realized if total else _ZERO,
                                 pnl.flows, ())

    def set_fee_rate(self, route: str, position: Position, fill_id: str, conversion: "HistoricalRate") -> None:
        base, quote = position.symbol.split("/")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            owner = db.execute("""
                SELECT venue,symbol,account FROM signal_positions WHERE route=? AND signal=?
            """, (route, position.signal)).fetchone()
            if owner is None or tuple(owner) != (position.venue, position.symbol, position.account):
                raise PositionError("Позиция изменилась. Повтори оценку комиссии.")
            record = next((row for row in self.records(route, position.signal, db=db) if row["billId"] == fill_id), None)
            if record is None:
                raise PositionError("Исполнение для оценки комиссии не найдено.")
            fill = Fill.from_record(record)
            if (
                not fill.fee or fill.fee_currency in (base, quote)
                or (conversion.venue, conversion.asset, conversion.quote) != (position.venue, fill.fee_currency, quote)
                or not conversion.rate.is_finite() or conversion.rate <= 0
                or conversion.observed_at != int(fill.stamp // 60) * 60 or not conversion.legs
            ):
                raise PositionError("Комиссия не подтверждена исторической котировкой.")
            legs = json.dumps([(leg.symbol, leg.native_id, leg.inverted) for leg in conversion.legs])
            saved = db.execute("""
                SELECT rate,source_at,source_legs FROM signal_fill_fee_rates WHERE route=? AND signal=? AND fill_id=?
            """, (route, position.signal, fill_id)).fetchone()
            if saved is not None:
                if (Decimal(saved["rate"]), saved["source_at"], saved["source_legs"]) != (
                    conversion.rate, conversion.observed_at, legs,
                ):
                    raise PositionError("Историческая оценка комиссии уже сохранена.")
                return
            db.execute("""
                INSERT INTO signal_fill_fee_rates(route,signal,fill_id,rate,source_at,source_legs)
                VALUES(?,?,?,?,?,?)
            """, (route, position.signal, fill_id, str(conversion.rate), conversion.observed_at, legs))

    def _position(self, db: Connection, row) -> Position:
        return _position(row["signal"], row["session"], row["venue"], row["symbol"], row["account"],
                         self._records(db, row["route"], row["signal"]))

    def get(self, route: str, signal: str) -> Position | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM signal_positions WHERE route=? AND signal=?", (route, signal)).fetchone()
            return self._position(db, row) if row is not None else None

    def positions(self, route: str, *, venue: str | None = None, session: int | None = None,
                  closed_since: float | None = None, db: Connection | None = None) -> list[Position]:
        if db is None:
            with closing(self.connect()) as connection:
                return self.positions(route, venue=venue, session=session, closed_since=closed_since, db=connection)
        rows = db.execute("""
            SELECT * FROM signal_positions WHERE route=?
            AND (? IS NULL OR venue=?) AND (? IS NULL OR session=?)
            AND (? IS NULL OR closed_at IS NULL OR closed_at>=?)
        """, (route, venue, venue, session, session, closed_since, closed_since))
        return [self._position(db, row) for row in rows]

    def open_positions(self, route: str) -> list[Position]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT * FROM signal_positions WHERE route=? AND closed_at IS NULL", (route,))
            return [self._position(db, row) for row in rows]

    def orders(self, route: str, signal: str) -> list[tuple[str, str]]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT order_id,side FROM signal_order_links WHERE route=? AND signal=?", (route, signal))
            return [(row["order_id"], row["side"]) for row in rows]

    @staticmethod
    def _linked_orders(db: Connection, route: str, signal: str | None, pending_only: bool) -> list[OrderLink]:
        rows = db.execute("""
            SELECT o.*,p.session FROM signal_order_links o JOIN signal_positions p
                ON p.route=o.route AND p.signal=o.signal
            WHERE o.route=? AND (? IS NULL OR o.signal=?) AND (?=0 OR o.reconciled=0)
            ORDER BY o.signal,o.side,o.order_id
        """, (route, signal, signal, pending_only))
        links = []
        for row in rows:
            if row["recorded_quantity"] is None:
                latest, identity, recorded = ExecutionLedger._fill_progress(json.loads(row["fills"]))
            else:
                latest, identity, recorded = row["latest_fill_at"], row["latest_fill_id"], Decimal(row["recorded_quantity"])
            links.append(OrderLink(
                row["route"], row["signal"], row["session"], row["venue"], row["symbol"], row["account"],
                row["order_id"], row["side"], row["bound_from"], latest,
                Decimal(row["remaining"]) if row["remaining"] is not None else None,
                bool(row["terminal"]) if row["terminal"] is not None else None, row["order_observed_at"],
                Decimal(row["executed"]) if row["executed"] is not None else None, bool(row["reconciled"]),
                identity, recorded, Decimal(row["limit_price"]) if row["limit_price"] is not None else None,
            ))
        return links

    def linked_orders(self, route: str, signal: str | None = None, *, pending_only: bool = False,
                      db: Connection | None = None) -> list[OrderLink]:
        if db is not None:
            return self._linked_orders(db, route, signal, pending_only)
        with closing(self.connect()) as connection:
            return self._linked_orders(connection, route, signal, pending_only)

    def unlinked_orders(self, venue: str, symbol: str, account: str, orders: Iterable[str]) -> set[str]:
        candidates = set(orders)
        if not candidates:
            return candidates
        with closing(self.connect()) as db:
            rows = db.execute("""
                SELECT order_id FROM signal_order_links WHERE venue=? AND symbol=? AND account=?
            """, (venue, symbol, account))
            return candidates.difference(row["order_id"] for row in rows)

    def verify_account(self, identity: VerifiedAccount) -> str:
        """Move this exact, authenticated credential's legacy links to the proven venue account."""
        venue, credential, stable = identity.venue, identity.credential, identity.stable
        if not venue or not credential or not _STABLE_ACCOUNT.fullmatch(stable):
            raise PositionError("Биржевой аккаунт не подтверждён.")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("""
                SELECT stable FROM verified_execution_accounts WHERE venue=? AND credential=?
            """, (venue, credential)).fetchone()
            if existing is not None and existing["stable"] != stable:
                raise PositionError("Биржа изменила подтверждённый аккаунт.")
            clash = db.execute("""
                SELECT 1 FROM signal_order_links legacy JOIN signal_order_links known
                    ON legacy.venue=known.venue AND legacy.symbol=known.symbol AND legacy.order_id=known.order_id
                WHERE legacy.venue=? AND legacy.account=? AND known.account=? LIMIT 1
            """, (venue, credential, stable)).fetchone()
            if clash is not None:
                raise PositionError("Обнаружены две привязки биржевого ордера. Нужна ручная сверка.")
            db.execute("UPDATE signal_positions SET account=? WHERE venue=? AND account=?", (stable, venue, credential))
            db.execute("UPDATE signal_order_links SET account=? WHERE venue=? AND account=?", (stable, venue, credential))
            db.execute("INSERT OR IGNORE INTO verified_execution_accounts VALUES(?,?,?)", (venue, credential, stable))
        return stable

    def bind(self, route: str, signal: str, session: int, venue: str, symbol: str, account: str,
             side: str, fills: Sequence[Fill], *, start: float | None = None,
             order_state: OrderState | None = None,
             on_change: Callable[[Connection, Position], None] | None = None) -> Position:
        if not fills:
            raise PositionError("Подтверждённые исполнения не найдены.")
        return self._apply(route, signal, session, venue, symbol, account, side, fills[0].order, fills,
                           start=start, state=order_state, existing_only=False, on_change=on_change)

    def refresh(self, link: OrderLink, fills: Sequence[Fill], state: OrderState | None = None,
                *, start: float | None = None,
                on_change: Callable[[Connection, Position], None] | None = None) -> Position:
        return self._apply(link.route, link.signal, link.session, link.venue, link.symbol, link.account,
                           link.side, link.order, fills, start=start, state=state, existing_only=True,
                           on_change=on_change)

    def _apply(self, route: str, signal: str, session: int, venue: str, symbol: str, account: str,
               side: str, order: str, fills: Sequence[Fill], *, start: float | None,
               state: OrderState | None, existing_only: bool,
               on_change: Callable[[Connection, Position], None] | None) -> Position:
        if side not in {"buy", "sell"}:
            raise PositionError("Подтверждённые исполнения не найдены.")
        try:
            spot_identity(venue, symbol)
        except MarketError as error:
            raise PositionError("Неподдерживаемая спотовая пара.") from error
        if start is not None and (not math.isfinite(start) or start < 0):
            raise PositionError("Время начала привязки ордера недействительно.")
        if not _IDENTITY.fullmatch(order) or any(
            fill.order != order or fill.side != side or not _IDENTITY.fullmatch(fill.id)
            or not math.isfinite(fill.stamp) or fill.stamp <= 0
            or any(not value.is_finite() for value in (fill.quantity, fill.price, fill.fee))
            or fill.quantity <= 0 or fill.price <= 0
            or (fill.quote_amount is not None and (not fill.quote_amount.is_finite() or fill.quote_amount <= 0))
            for fill in fills
        ):
            raise PositionError("Данные исполнения ордера неполные.")
        if state is not None and (
            (state.order, state.side) != (order, side) or not math.isfinite(state.observed_at) or state.observed_at <= 0
            or (state.created_at is not None and (not math.isfinite(state.created_at)
                                                   or not 0 < state.created_at <= state.observed_at + 2))
            or any(x is not None and (not x.is_finite() or x < 0) for x in (state.remaining, state.executed))
            or (state.limit_price is not None and (not state.limit_price.is_finite() or state.limit_price <= 0))
            or (state.terminal and state.remaining != _ZERO)
        ):
            raise PositionError("Статус биржевого ордера не подтверждён.")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            position = db.execute(
                "SELECT * FROM signal_positions WHERE route=? AND signal=?", (route, signal),
            ).fetchone()
            existing = db.execute("""
                SELECT * FROM signal_order_links
                WHERE venue=? AND symbol=? AND account=? AND order_id=?
            """, (venue, symbol, account, order)).fetchone()
            if existing is not None and (existing["route"], existing["signal"], existing["side"]) != (route, signal, side):
                raise PositionError("Этот ордер уже связан с другой карточкой.")
            if existing is None and existing_only:
                raise PositionError("Привязка ордера изменилась. Повтори сверку.")
            if existing is not None and existing["bound_from"] is not None:
                start = existing["bound_from"]
            if (existing is None and start is not None and state is not None
                    and state.created_at is not None and state.created_at < start):
                raise PositionError("Ордер выставлен до получения карточки.")
            accepted = [fill for fill in fills if start is None or fill.stamp >= start]
            if existing is None and not accepted:
                raise PositionError("Подтверждённые исполнения не найдены.")
            if position is None:
                active = db.execute(
                    "SELECT COUNT(*) FROM signal_positions WHERE route=? AND closed_at IS NULL", (route,),
                ).fetchone()[0]
                if side != "buy" or active >= MAX_OPEN_POSITIONS:
                    raise PositionError("Сначала привяжи покупку. Одновременно можно вести до 16 открытых позиций.")
                db.execute("""
                    INSERT INTO signal_positions(route,signal,session,venue,symbol,account) VALUES(?,?,?,?,?,?)
                """, (route, signal, session, venue, symbol, account))
            elif (position["session"], position["venue"], position["symbol"], position["account"]) != (
                session, venue, symbol, account,
            ):
                raise PositionError("Аккаунт или рынок ордера не совпадает с карточкой.")
            elif side == "buy" and existing is None:
                raise PositionError("У карточки уже есть ордер покупки.")

            records = {row["billId"]: row for row in json.loads(existing["fills"])} if existing is not None else {}
            for fill in accepted:
                record = fill.record(symbol)
                if records.setdefault(fill.id, record) != record:
                    raise PositionError("Биржа изменила ранее учтённое исполнение.")
            order_records = list(records.values())
            observed, remaining, terminal, executed, limit_price = self._order_progress(existing, state)
            latest, identity, recorded = self._fill_progress(order_records)
            reconciled = bool(terminal and executed is not None and recorded == Decimal(executed))
            db.execute("""
                INSERT INTO signal_order_links(venue,symbol,account,order_id,route,signal,side,fills,
                    bound_from,latest_fill_at,remaining,terminal,order_observed_at,executed,reconciled,
                    latest_fill_id,recorded_quantity,limit_price)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(venue,symbol,account,order_id) DO UPDATE SET fills=excluded.fills,
                    bound_from=excluded.bound_from,latest_fill_at=excluded.latest_fill_at,remaining=excluded.remaining,
                    terminal=excluded.terminal,order_observed_at=excluded.order_observed_at,
                    executed=excluded.executed,reconciled=excluded.reconciled,
                    latest_fill_id=excluded.latest_fill_id,recorded_quantity=excluded.recorded_quantity,
                    limit_price=excluded.limit_price
            """, (venue, symbol, account, order, route, signal, side, json.dumps(order_records),
                  start, latest, remaining, terminal, observed, executed, reconciled, identity, str(recorded), limit_price))
            updated = _position(signal, session, venue, symbol, account, self._records(db, route, signal))
            db.execute("UPDATE signal_positions SET closed_at=? WHERE route=? AND signal=?",
                       (updated.closed_at, route, signal))
            if on_change is not None:
                on_change(db, updated)
            return updated

    @staticmethod
    def _fill_progress(fills: list[dict]) -> tuple[float, str, Decimal]:
        latest = max(int(fill["fillTime"]) / 1000 for fill in fills)
        identity = max((fill["billId"] for fill in fills), key=int)
        recorded = sum((Decimal(fill["fillSz"]) for fill in fills), _ZERO)
        return latest, identity, recorded

    @staticmethod
    def _order_progress(existing: Row | None, state: OrderState | None):
        old = ((existing["order_observed_at"], existing["remaining"], existing["terminal"],
                existing["executed"], existing["limit_price"])
               if existing is not None else (None, None, None, None, None))
        observed, _, terminal, executed, _ = old
        if state is None or (observed is not None and state.observed_at < observed):
            return old
        if (terminal and not state.terminal) or (executed is not None and
                                                 (state.executed is None or state.executed < Decimal(executed))):
            return old
        return (state.observed_at, str(state.remaining) if state.remaining is not None else None, state.terminal,
                str(state.executed) if state.executed is not None else None,
                str(state.limit_price) if state.limit_price is not None else None)

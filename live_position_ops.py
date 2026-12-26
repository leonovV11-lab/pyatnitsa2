"""Refresh owner signal cards and reconcile their manually traded positions."""

import asyncio
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal, DecimalException
from sqlite3 import Connection, OperationalError

from live_account_risk import (
    AccountRiskBook,
    AccountScope,
    RiskUsage,
    common_shock,
    envelope,
    moscow_day_start,
    reservation_exposure,
)
from live_checked_plan import CheckedPlan, checked_plan, require_entry_confirmation
from live_execution_ledger import (
    MAX_OPEN_POSITIONS,
    ExecutionLedger,
    Fill,
    OrderLink,
    Position,
    PositionError,
    execution_sync_is_fresh,
)
from live_fx import FxConverter
from live_market_radar import MarketRadar
from live_position_report import (
    daily_target_report,
    has_unresolved_purchase,
    has_unresolved_sale,
    position_statistics,
    record_depth_mark,
    record_session_window_mark,
    session_window_report,
    weekly_target_report,
)
from live_pressure_watch import watch_digest
from live_session import Session, SessionJournal, moscow_week_start
from live_session_pnl import FillHistoryUnavailable
from live_trade_notices import TradeNotices
from live_venue_readers import VenueReader
from market import (
    DEFAULT_QUOTE_MAX_AGE,
    SUPPORTED_EXCHANGES,
    InstrumentRules,
    Market,
    MarketError,
    OrderBook,
)
from market_evidence import load_fresh_quotes

_ACTION = re.compile(r"ps:([rbskix]):([a-f0-9]{32})(?::([0-9]{1,24}))?")
_ZERO = Decimal(0)
_ONE = Decimal(1)
_PURCHASE_DISCOVERY_GRACE = 120
_PURCHASE_HISTORY_WINDOW = 23 * 3600


@dataclass(frozen=True)
class PositionReply:
    text: str
    choices: tuple[tuple[str, str], ...] = ()
    reply_to: int | None = None
    plan_ref: tuple[str, str] | None = None
    partial_coverage: bool = False


def _decimal(value) -> Decimal:
    return Decimal(str(value))


def _short(value: Decimal) -> str:
    return f"{value:.8g}"


def _fixed(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _quote_label(depth: OrderBook) -> str:
    at = datetime.fromtimestamp(depth.observed_at, UTC).strftime("%H:%M:%S")
    if depth.source_at is None:
        return f"Стакан проверен, начало запроса {at} UTC. Биржевой метки нет."
    exchange = datetime.fromtimestamp(depth.source_at, UTC).strftime("%H:%M:%S")
    return f"Стакан проверен, метка биржи {exchange} UTC, отсчёт возраста с {at} UTC."


def _wallet_asks(
    db: Connection, venue: str, assets: set[str], conversion: Mapping[str, Decimal], now: float,
) -> dict[str, Decimal]:
    """Reuse only contemporaneous quotes from this venue. Never fetch an extra wallet price."""
    conversion = {**conversion, "USDT": _ONE}
    prices = {asset: _ONE / rate for asset, rate in conversion.items() if asset in assets}
    missing = assets.difference(prices, {"USDT"})
    if not missing:
        return prices
    latest: dict[str, float] = {}
    queries = {
        "market_quote_samples": """
            SELECT symbol,observed_at,bid,ask,bid_size,ask_size FROM market_quote_samples
            WHERE venue=? AND observed_at BETWEEN ? AND ?
        """,
        "market_entry_observations": """
            SELECT symbol,json_extract(payload,'$.quote.observed_at'),
                   json_extract(payload,'$.quote.bid'),json_extract(payload,'$.quote.ask'),
                   json_extract(payload,'$.quote.bid_size'),json_extract(payload,'$.quote.ask_size')
            FROM market_entry_observations
            WHERE venue=? AND observed_at BETWEEN ? AND ? AND json_valid(payload)
        """,
    }
    for table, sql in queries.items():
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            continue
        for symbol, observed, bid, ask, bid_size, ask_size in db.execute(
            sql, (venue, now - DEFAULT_QUOTE_MAX_AGE, now),
        ):
            if not isinstance(symbol, str) or symbol.count("/") != 1:
                continue
            asset, currency = symbol.split("/")
            if (asset not in missing or currency not in conversion
                    or not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
                               for value in (observed, bid, ask, bid_size, ask_size))
                    or not 0 <= now - observed <= DEFAULT_QUOTE_MAX_AGE
                    or bid > ask or observed < latest.get(asset, 0)):
                continue
            price = _decimal(ask) / conversion[currency]
            if observed == latest.get(asset):
                price = max(price, prices[asset])
            latest[asset] = observed
            prices[asset] = price
    return prices


def _modeled_size(
    rules: InstrumentRules, depth: OrderBook, plan: dict, *, spendable: Decimal, risk: Decimal,
) -> tuple[Decimal, Decimal, Decimal]:
    model = checked_plan(rules, depth, plan, spendable=spendable, risk=risk)
    return model.price, model.quantity, model.average_price


def deployed_revision() -> str | None:
    value = os.environ.get("RAILWAY_GIT_COMMIT_SHA", "")
    return value[:8] if re.fullmatch(r"[0-9a-f]{40}", value) else None


class PositionOperations:
    def __init__(
        self, ledger: ExecutionLedger, sessions: SessionJournal, route: str,
        markets: Mapping[str, Market], readers: Mapping[str, VenueReader],
        is_current: Callable[[dict, float], bool],
    ):
        self.ledger = ledger
        self.sessions = sessions
        self.route = route
        self.markets = markets
        self.readers = readers
        self.is_current = is_current
        self.risk = AccountRiskBook(ledger.connect)
        self.notices = TradeNotices(ledger.connect)
        self.fx = {venue: FxConverter(market) for venue, market in markets.items()}
        self.balance_checked: dict[str, float] = {}
        self.purchase_health: dict[str, str] = {}
        self.sync_health: dict[str, tuple[float, int, int]] = {}
        self.marks: dict[str, tuple[float, Decimal]] = {}
        self.source_health: dict[str, str] = {}
        self.catalog_health: dict[str, str] = {}
        self.scan_summary: tuple[int, str] | None = None
        self.radar: MarketRadar | None = None
        with closing(self.ledger.connect()) as db, db:
            for table in ("market_quote_samples", "market_entry_observations"):
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                    db.execute(f"CREATE INDEX IF NOT EXISTS risk_{table}_time ON {table}(venue,observed_at)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS position_entry_checks (
                    route TEXT NOT NULL, signal TEXT NOT NULL, checked_at REAL NOT NULL,
                    sized INTEGER NOT NULL, reason TEXT, PRIMARY KEY(route,signal)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS position_depth_marks (
                    route TEXT NOT NULL, signal TEXT NOT NULL, observed_at REAL NOT NULL, source_at REAL,
                    quantity TEXT NOT NULL, proceeds TEXT NOT NULL, PRIMARY KEY(route,signal)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS session_window_marks (
                    route TEXT NOT NULL, signal TEXT NOT NULL, observed_at REAL NOT NULL,
                    quantity TEXT NOT NULL, proceeds TEXT NOT NULL, source_at REAL, PRIMARY KEY(route,signal)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS signal_size_reservations (
                    route TEXT NOT NULL, signal TEXT NOT NULL, session INTEGER NOT NULL,
                    quote TEXT NOT NULL, value_usdt TEXT NOT NULL, risk_usdt TEXT NOT NULL,
                    native_value TEXT NOT NULL, expires_at REAL NOT NULL,
                    PRIMARY KEY(route,signal)
                )
            """)
            db.execute("BEGIN IMMEDIATE")
            if "source_at" not in {row["name"] for row in db.execute("PRAGMA table_info(session_window_marks)")}:
                db.execute("ALTER TABLE session_window_marks ADD COLUMN source_at REAL")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(signal_size_reservations)")}
            for field in ("venue", "account"):
                if field not in columns:
                    db.execute(f"ALTER TABLE signal_size_reservations ADD COLUMN {field} TEXT")
            db.execute("""
                CREATE TABLE IF NOT EXISTS signal_owner_skips (
                    route TEXT NOT NULL, signal TEXT NOT NULL, stamp REAL NOT NULL,
                    PRIMARY KEY(route,signal)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS unlinked_sales (
                    route TEXT NOT NULL, venue TEXT NOT NULL, account TEXT NOT NULL, symbol TEXT NOT NULL,
                    order_id TEXT NOT NULL, state TEXT NOT NULL,
                    PRIMARY KEY(route,venue,account,symbol,order_id)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS execution_sync (
                    route TEXT NOT NULL, venue TEXT NOT NULL, account TEXT NOT NULL,
                    checked_at REAL NOT NULL, last_success REAL, matched INTEGER NOT NULL, total INTEGER NOT NULL,
                    PRIMARY KEY(route,venue,account)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS execution_sale_cursors (
                    route TEXT NOT NULL, venue TEXT NOT NULL, account TEXT NOT NULL, symbol TEXT NOT NULL,
                    next_from REAL NOT NULL, coverage_from REAL,
                    PRIMARY KEY(route,venue,account,symbol)
                )
            """)
            # Keep the first monitoring boundary across restarts. A failed poll, including
            # identity verification, must never advance coverage or silently lose a card.
            db.execute("""
                CREATE TABLE IF NOT EXISTS purchase_monitor (
                    route TEXT NOT NULL, venue TEXT NOT NULL, since REAL NOT NULL,
                    PRIMARY KEY(route,venue)
                )
            """)
            for venue in readers:
                if db.execute("INSERT OR IGNORE INTO purchase_monitor VALUES(?,?,?)",
                              (route, venue, time.time() - _PURCHASE_DISCOVERY_GRACE)).rowcount:
                    # An earlier version could mark 0/0 as a successful read.
                    db.execute("UPDATE execution_sync SET last_success=NULL WHERE route=? AND venue=? AND total=0",
                               (route, venue))
            db.execute("""
                CREATE TABLE IF NOT EXISTS purchase_coverage (
                    route TEXT NOT NULL, signal TEXT NOT NULL, account TEXT NOT NULL, through REAL,
                    PRIMARY KEY(route,signal)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS unlinked_buys (
                    route TEXT NOT NULL, venue TEXT NOT NULL, account TEXT NOT NULL, symbol TEXT NOT NULL,
                    order_id TEXT NOT NULL, signal TEXT NOT NULL, state TEXT NOT NULL,
                    PRIMARY KEY(route,venue,account,symbol,order_id,signal)
                )
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(execution_sale_cursors)")}
            if "coverage_from" not in columns:
                db.execute("ALTER TABLE execution_sale_cursors ADD COLUMN coverage_from REAL")

    def _card(
        self, signal_id: str, message_id: int | None = None, *, db: Connection | None = None,
    ) -> dict | None:
        if db is None:
            with closing(self.ledger.connect()) as connection:
                return self._card(signal_id, message_id, db=connection)
        row = db.execute("""
            SELECT s.payload,d.message_id,d.sent_at
            FROM live_setups s JOIN telegram_deliveries d ON d.signal_id=s.id
            WHERE s.id=? AND d.route=? AND d.state='sent'
        """, (signal_id, self.route)).fetchone()
        if row is None or (message_id is not None and row["message_id"] != message_id):
            return None
        payload = json.loads(row["payload"])
        if type(payload.get("session_id")) is not int:
            return None
        payload["delivered_at"] = row["sent_at"]
        payload["telegram_message_id"] = row["message_id"]
        return payload

    def status(self) -> str:
        rows = [f"{source}: {state}" for source, state in sorted(self.source_health.items()) if state != "ok"]
        lines = [f"Открытых привязанных позиций {len(self.ledger.open_positions(self.route))}/{MAX_OPEN_POSITIONS}."]
        if revision := deployed_revision():
            lines.append(f"Версия Railway · {revision}")
        session = self.sessions.active(self.route, as_of=time.time())
        if session is not None:
            summary = self.scan_summary
            if summary is not None and summary[0] == session.id:
                lines.append(f"Последняя проверка · {summary[1]}")
            else:
                lines.append("Результат проверки рынка для этой сессии ещё недоступен.")
        if self.catalog_health:
            lines.append("Каталоги · " + ", ".join(
                f"{venue.upper()} {state}" for venue, state in sorted(self.catalog_health.items())
            ))
        if rows:
            lines.append("Недоступные ленты · " + ", ".join(rows))
        elif self.source_health:
            lines.append("Проверенные новостные ленты доступны.")
        for venue in sorted(set(self.markets) | set(self.readers)):
            if venue not in self.readers:
                label = "Read не подключён" if venue in SUPPORTED_EXCHANGES else "публичные данные"
                lines.append(f"{venue.upper()} · {label}.")
                continue
            now = time.time()
            stamp, synced, expected = self.sync_health.get(venue, (0.0, 0, 0))
            if venue not in self.sync_health:
                state = "ожидаю первую сверку"
            elif not expected:
                state = "нет новых проверок исполнений"
            elif synced != expected:
                state = f"сверка неполная {synced}/{expected} · проверь /positions"
            elif not execution_sync_is_fresh(stamp, as_of=now):
                state = "сверка устарела"
            else:
                state = f"сверка {synced}/{expected}"
            if stamp > 0 and stamp <= now:
                state += f" · последняя полная {int(now - stamp)} с назад"
            balance = self.balance_checked.get(venue)
            age = int(now - balance) if balance is not None and balance <= now else None
            label = f"{age} с назад" if age is not None else "нет подтверждения"
            if age is not None and age > DEFAULT_QUOTE_MAX_AGE:
                label += " (устарел)"
            if history := self.purchase_health.get(venue):
                state += f" · {history}"
            lines.append(f"{venue.upper()} · {state}. Остаток для расчёта · {label}.")
        unhealthy = self.notices.health(self.route)
        if failed := unhealthy.get("unconfirmed", 0) + unhealthy.get("rejected", 0):
            lines.append(f"Уведомлений без подтверждённой доставки {failed}.")
        return "\n".join(lines)

    async def callback(self, data: object, message_id: int | None) -> PositionReply | None:
        match = _ACTION.fullmatch(data) if isinstance(data, str) else None
        if match is None:
            return None
        action, signal, order = match.groups()
        card = self._card(signal, message_id if order is None else None)
        if card is None:
            return PositionReply("Карточка этой сессии не найдена.")
        if action == "x":
            reader = self.readers.get(card["venue"])
            if reader is None or order is None:
                return None
            try:
                async with asyncio.timeout(6):
                    account = self.ledger.verify_account(await reader.verified_account())
            except (TimeoutError, FillHistoryUnavailable, PositionError):
                return PositionReply("Аккаунт пока не подтверждён. Повтори проверку позже.")
            with closing(self.ledger.connect()) as db, db:
                args = (self.route, card["venue"], account, card["symbol"], order)
                changed = db.execute("""
                    UPDATE unlinked_buys SET state='ignored'
                    WHERE route=? AND venue=? AND account=? AND symbol=? AND order_id=? AND state='pending'
                    AND EXISTS (SELECT 1 FROM unlinked_buys WHERE route=? AND venue=? AND account=?
                                AND symbol=? AND order_id=? AND signal=?)
                """, (*args, *args, signal)).rowcount
                if changed:
                    db.execute("""
                        UPDATE trade_notices SET state='superseded'
                        WHERE route=? AND identity=? AND state IN ('pending','prepared')
                    """, (self.route, "purchase:" + ":".join(args[1:])))
            return PositionReply("Отметил покупку как отдельную сделку." if changed else "Покупка уже обработана.")
        if action == "i" and order is not None:
            position = self.ledger.get(self.route, signal)
            if position is None:
                return PositionReply("Привязка позиции не найдена.")
            with closing(self.ledger.connect()) as db, db:
                changed = db.execute("""
                    UPDATE unlinked_sales SET state='ignored'
                    WHERE route=? AND venue=? AND account=? AND symbol=? AND order_id=? AND state='pending'
                """, (self.route, position.venue, position.account, position.symbol, order)).rowcount
            return PositionReply("Отметил, что продажа относится к другой сделке." if changed
                                 else "Эта продажа уже обработана.")
        if action == "k" and order is None:
            with closing(self.ledger.connect()) as db, db:
                db.execute("INSERT OR IGNORE INTO signal_owner_skips VALUES(?,?,?)",
                           (self.route, signal, time.time()))
                db.execute("DELETE FROM signal_size_reservations WHERE route=? AND signal=?",
                           (self.route, signal))
            return PositionReply("Карточка отмечена как пропущенная.", reply_to=card["telegram_message_id"])
        if (order is not None and action in {"r", "k"}) or action == "i":
            return None
        try:
            async with asyncio.timeout(12):
                reply = await self._recheck(card) if action == "r" else await self._order_action(card, action, order)
        except (TimeoutError, FillHistoryUnavailable):
            reply = PositionReply("Биржа пока не подтвердила данные. Попробуй ещё раз.")
        except PositionError as error:
            reply = PositionReply(str(error))
        except (MarketError, DecimalException):
            reply = PositionReply("Вход сейчас не подтверждён по цене, глубине или правилам этой пары.")
        if action == "r":
            checked_at = time.time()
            stamp = datetime.fromtimestamp(checked_at, UTC).strftime("%H:%M:%S")
            label = "Объём рассчитан" if reply.plan_ref else "Объём не рассчитан"
            if reply.partial_coverage:
                label = "Условный объём по проверенной части"
            with closing(self.ledger.connect()) as db, db:
                db.execute("INSERT OR REPLACE INTO position_entry_checks VALUES(?,?,?,?,?)",
                           (self.route, signal, checked_at, int(reply.plan_ref is not None),
                            None if reply.plan_ref else reply.text[:240]))
            reply = replace(reply, text=f"{label} · {stamp} UTC.\n{reply.text}")
        return replace(reply, reply_to=card["telegram_message_id"])

    async def command(self, text: str) -> PositionReply | None:
        words = text.strip().split()
        if not words:
            return None
        command = words[0].casefold()
        if command in ("/radar", "/radar_on", "/radar_off"):
            now = time.time()
            session = self.sessions.active(self.route, as_of=now)
            if session is None or not session.venue:
                return PositionReply("Для обзора рынка начни сессию через /start.")
            if self.radar is None:
                return PositionReply("Обзор всех котировок в этом режиме отключён. Доступна команда /watch.")
            if command != "/radar_off" and self.markets.get(session.venue) is None:
                return PositionReply("Биржа сессии пока не подключена. После восстановления котировок повтори команду.")
            if command != "/radar":
                enabled = command == "/radar_on"
                self.radar.follow(session.id, session.venue, enabled)
                if enabled:
                    return PositionReply("При появлении новых движений пришлю обзор не чаще раза в минуту. "
                                         "Это наблюдения за котировками. /radar_off — выключить до конца сессии.")
                return PositionReply("Обзоры отключены. Проверка рынка и обычные карточки продолжаются.")
            detail = self.radar.report(session.id, session.venue, now=now)
            return PositionReply(f"{session.venue.upper()} · {detail}")
        if command == "/watch":
            now = time.time()
            session = self.sessions.active(self.route, as_of=now)
            if session is None or not session.venue or session.started_at is None:
                return PositionReply("Для наблюдений начни сессию через /start.")
            return PositionReply(watch_digest(self.ledger.connect, session.venue, session.id, session.started_at, now))
        if command == "/positions":
            opened = self.ledger.open_positions(self.route)
            text = "\n".join(self._live_position_line(position) for position in opened)
            text = text or "Связанных открытых позиций пока нет."
            with closing(self.ledger.connect()) as db:
                buys = db.execute("""
                    SELECT b.signal,b.symbol,b.venue,b.order_id FROM unlinked_buys b
                    WHERE b.route=? AND b.state='pending' AND NOT EXISTS (
                        SELECT 1 FROM signal_order_links l WHERE l.venue=b.venue AND l.symbol=b.symbol
                        AND l.account=b.account AND l.order_id=b.order_id
                    ) ORDER BY b.order_id,b.signal LIMIT 4
                """, (self.route,)).fetchall()
                sales = db.execute("""
                    SELECT p.signal,p.symbol,p.venue,sale.order_id,p.closed_at FROM unlinked_sales sale
                    JOIN signal_positions p ON p.route=sale.route AND p.venue=sale.venue
                      AND p.symbol=sale.symbol AND p.account=sale.account
                    WHERE sale.route=? AND sale.state='pending'
                      AND (p.closed_at IS NULL OR p.signal=(
                          SELECT prev.signal FROM signal_positions prev WHERE prev.route=sale.route
                          AND prev.venue=sale.venue AND prev.account=sale.account AND prev.symbol=sale.symbol
                          ORDER BY prev.closed_at IS NULL DESC,prev.closed_at DESC LIMIT 1
                      ))
                      AND NOT EXISTS (
                        SELECT 1 FROM signal_order_links link WHERE link.venue=sale.venue AND link.symbol=sale.symbol
                          AND link.account=sale.account AND link.order_id=sale.order_id
                      ) ORDER BY sale.order_id,p.signal LIMIT 4
                """, (self.route,)).fetchall()
            choices = []
            for sale in sales:
                signal, symbol, venue, order, closed = tuple(sale)
                if closed is None:
                    choices.append((f"{venue.upper()} {symbol} · №{order} к {signal[:6]}", f"ps:s:{signal}:{order}"))
                choices.append((f"№{order} · другая сделка", f"ps:i:{signal}:{order}"))
            for buy in buys:
                signal, symbol, venue, order = tuple(buy)
                choices.extend(((f"{venue.upper()} {symbol} · №{order} к {signal[:6]}", f"ps:b:{signal}:{order}"),
                                (f"№{order} · другая покупка", f"ps:x:{signal}:{order}")))
            if sales:
                text += "\nЕсть продажи, требующие привязки."
            if buys:
                text += "\nЕсть покупки, требующие привязки."
            return PositionReply(text, tuple(choices))
        if command in {"/stats", "/day", "/week"}:
            if len(words) > 2:
                return PositionReply(f"Формат {command} OKX или {command} Binance.")
            now = time.time()
            venue = words[1].casefold() if len(words) == 2 else None
            if venue is None:
                session = self.sessions.reportable(self.route, as_of=now)
                venue = session.venue if session is not None else None
            if venue is None or venue not in self.markets:
                return PositionReply(f"Укажи площадку. Например, {command} OKX.")
            if command in {"/day", "/week"}:
                report = weekly_target_report if command == "/week" else daily_target_report
                return PositionReply(report(
                    self.ledger, self.route, venue=venue, as_of=now, read_configured=venue in self.readers,
                ))
            return PositionReply(f"📊 {venue.upper()}\n" + self._statistics(venue=venue))
        if command in {"/buy_id", "/sell_id"}:
            if len(words) != 3:
                return PositionReply(f"Формат {command} ID_карточки ID_ордера.")
            action = "b" if command == "/buy_id" else "s"
            return await self.callback(f"ps:{action}:{words[1]}:{words[2]}", None) or PositionReply(
                "Проверь ID карточки и ордера.",
            )
        return None

    async def _recheck(self, card: dict) -> PositionReply:
        venue, symbol, plan = card["venue"], card["symbol"], dict(card["plan"])
        now = time.time()
        active = self.sessions.active(self.route, as_of=now)
        if active is None or active.id != card["session_id"] or not self.is_current(card, now):
            return PositionReply("Срок входа по карточке истёк. Поиск сигналов продолжается.")
        if active.budget is None:
            return PositionReply("Сначала укажи бюджет сессии.")
        if position := self.ledger.get(self.route, card["id"]):
            return PositionReply(self._live_position_line(position))
        market = self.markets.get(venue)
        if market is None:
            return PositionReply("Биржа ещё проходит проверку. Попробуй обновить карточку чуть позже.")
        base, quote = symbol.split("/")
        initial = dict(active.starting_holdings or ())
        ownership = ""
        if base in initial:
            quantity = initial[base]
            amount = f" {_fixed(quantity)}" if quantity is not None else ""
            ownership = (f"\nВ начале сессии ты указал {base}{amount}. "
                         "Если этот остаток ещё есть, покупка увеличит долю актива.")
        reader = self.readers.get(venue)
        if reader is None:
            depth = await market.depth(symbol)
            if (depth.venue, depth.symbol) != (venue, symbol) or not depth.bids or not depth.asks:
                raise MarketError("Order book market mismatch")
            ask = depth.asks[0][0]
            rechecked_at = time.time()
            if (not self.is_current(card, rechecked_at) or not 0 <= rechecked_at - depth.observed_at <= DEFAULT_QUOTE_MAX_AGE
                    or not _decimal(plan["entry_min"]) <= ask <= _decimal(plan["entry_max"])):
                return PositionReply("Текущая цена вышла за условия входа.")
            require_entry_confirmation(plan, depth.bids[0][0])
            access = ("Для расчёта объёма нужен Read." if venue in SUPPORTED_EXCHANGES
                      else "Подключены публичные данные. Размер позиции по счёту недоступен.")
            return PositionReply(f"{symbol} · {venue.upper()} · текущая цена покупки {_fixed(ask)} {quote}. "
                                 f"{access} {_quote_label(depth)}{ownership}")
        rules = await market.instrument_rules(symbol)
        if (rules.venue, rules.symbol, rules.base, rules.quote) != (venue, symbol, base, quote):
            raise PositionError("Правила биржи не соответствуют выбранной паре.")
        account = self.ledger.verify_account(await reader.verified_account())
        scope = AccountScope(self.route, venue, account)
        day = moscow_day_start(time.time())
        currencies = {position.symbol.split("/")[1] for position in self.ledger.positions(self.route, venue=venue)
                      if position.account == account and (position.closed_at is None or position.closed_at >= day)}
        currencies.update(
            link.symbol.split("/")[1] for link in self.ledger.linked_orders(self.route, pending_only=True)
            if (link.venue, link.account, link.side) == (venue, account, "buy")
        )
        ordered_currencies = sorted(currencies | {rules.quote})
        try:
            plan["fee_rate"] = max(_decimal(plan["fee_rate"]), await reader.fee_rate(symbol))
            fee_label = "тариф аккаунта учтён"
        except FillHistoryUnavailable:
            fee_label = "комиссия оценочная"
        self.balance_checked.pop(venue, None)
        wallet_started = time.time()
        wallet, depth, rates = await asyncio.gather(
            reader.wallet(include_funding=False), market.depth(symbol),
            asyncio.gather(*(self.fx[venue].quote_per_usdt(currency) for currency in ordered_currencies)),
        )
        balance = dict(wallet.available_by_asset).get(quote, _ZERO)
        holdings = dict(wallet.holdings)
        if not balance.is_finite() or balance < _ZERO:
            raise PositionError("Биржа не подтвердила доступный остаток.")
        self.balance_checked[venue] = wallet_started
        conversion = dict(zip(ordered_currencies, rates, strict=True))
        model, version, usage = self._reserve(card, active, scope, rules, depth, plan, balance, conversion,
                                               wallet_started, wallet_holdings=holdings)
        total, shock_loss, largest = common_shock(usage, base, model.notional_with_cost / conversion[quote])
        breakdown = ", ".join(f"{asset} {_short(value)} ({value * 100 / active.budget:.1f}% бюджета)"
                              for asset, value in largest)
        portfolio = (f"\n{usage.wallet.describe()}\nС новым входом учтено {_short(total)} USDT на этой бирже, "
                     "включая резервы и остатки ордеров покупки. "
                     f"При общем падении на 5% сценарная потеря около {_short(shock_loss)} USDT. "
                     f"Крупнейшие доли в USDT · {breakdown}.")
        if usage.daily_left_usdt is not None:
            stop_loss = usage.open_risk_usdt + usage.pending_risk_usdt + model.stressed_loss / conversion[quote]
            portfolio += (f"\nПо стопам ≈{_short(stop_loss)} USDT. Из двух сценариев учитывается больший убыток. "
                          f"После реализованных потерь дневной остаток лимита {_fixed(usage.daily_left_usdt)} USDT.")
        if usage.unlinked_base_cost:
            portfolio += (f"\nВ учтённую сумму входит остаток {base} вне привязанных сделок "
                          f"≈{_short(usage.unlinked_base_cost)} USDT по текущей цене покупки.")
        text = (f"{symbol} · {venue.upper()}\nОбъём сценария {_fixed(model.quantity)} {rules.base}. "
                f"Предел цены {_fixed(model.price)} {rules.quote}. Стакан даёт среднюю {_short(model.average_price)}. "
                f"Потери по сценарию {_short(model.stressed_loss)} {rules.quote} · {fee_label}.\n"
                f"Стоп {_fixed(model.stop)} · цели {_fixed(model.tp1)} и {_fixed(model.tp2)} {rules.quote}. "
                f"К первой цели {_fixed(model.tp1_quantity)} {rules.base}, ко второй {_fixed(model.tp2_quantity)}. "
                f"Доходность к риску после издержек {_short(model.stressed_ratio)}.")
        return PositionReply(text + "\n" + _quote_label(depth) + ownership + portfolio,
                             plan_ref=(card["id"], version), partial_coverage=bool(usage.wallet.unpriced))

    def confirm_shown(self, reply: PositionReply, *, as_of: float) -> None:
        if reply.plan_ref:
            self.risk.mark_shown(self.route, *reply.plan_ref, as_of)

    def _reserve(
        self, card: dict, session: Session, scope: AccountScope, rules: InstrumentRules, depth: OrderBook,
        plan: dict, balance: Decimal, conversion: dict[str, Decimal], wallet_started: float,
        *, wallet_holdings: Mapping[str, Decimal] | None = None,
    ) -> tuple[CheckedPlan, str, RiskUsage]:
        budget = session.budget
        if budget is None or not budget.is_finite() or budget <= 0:
            raise PositionError("Укажи бюджет сессии.")
        if (rules.quote not in conversion or any(not rate.is_finite() or rate <= 0 for rate in conversion.values())):
            raise PositionError("Нет подтверждённого курса пересчёта.")
        if (rules.venue, rules.symbol) != (depth.venue, depth.symbol) or rules.venue != scope.venue:
            raise PositionError("Биржа или торговая пара стакана и правил расчёта не совпадают.")
        with closing(self.ledger.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            current = self.sessions.active(self.route, as_of=now, db=db)
            if current is None or current != session or not self.is_current(card, now):
                raise PositionError("Пока сверял остаток и стакан, условия входа изменились.")
            if not 0 <= now - wallet_started <= DEFAULT_QUOTE_MAX_AGE:
                raise PositionError("Остаток успел устареть. Повтори проверку входа.")
            signal = card["id"]
            db.execute("DELETE FROM signal_size_reservations WHERE route=? AND expires_at<=?", (self.route, now))
            positions = self.ledger.positions(self.route, db=db)
            if any(position.signal == signal for position in positions):
                raise PositionError("Покупка по этой карточке уже привязана.")
            pending = self.ledger.linked_orders(self.route, pending_only=True, db=db)
            held_signals = {position.signal for position in positions if position.closed_at is None}
            held_signals.update(link.signal for link in pending)
            holds = db.execute("""
                SELECT h.*, s.symbol FROM signal_size_reservations h
                LEFT JOIN live_setups s ON s.id=h.signal
                WHERE h.route=? AND h.signal!=?
                AND NOT EXISTS (SELECT 1 FROM signal_positions p WHERE p.route=h.route AND p.signal=h.signal)
            """, (self.route, signal)).fetchall()
            held_signals.update(hold["signal"] for hold in holds)
            if len(held_signals) >= MAX_OPEN_POSITIONS:
                raise PositionError("Все 16 мест заняты позициями, ордерами или резервами.")
            if any(hold["venue"] is None for hold in holds):
                raise PositionError("Жду истечения резерва из предыдущей версии бота.")
            pending_buys = {link.signal for link in pending
                            if (link.venue, link.account, link.side) == (scope.venue, scope.account, "buy")}
            own_holds = [hold for hold in holds if (hold["venue"], hold["account"]) == (scope.venue, scope.account)
                         and hold["signal"] not in pending_buys]
            usage = self._risk_usage(db, scope, positions, pending, own_holds, conversion, now,
                                     event_id=card.get("event_id"))
            reserved = sum((Decimal(hold["native_value"]) for hold in own_holds if hold["quote"] == rules.quote), _ZERO)
            rate = conversion[rules.quote]
            first_budget = self.sessions.first_budget(db, self.route, scope.venue, start=moscow_day_start(now), end=now)
            allowance = self.risk.daily_limit(db, scope, now, first_budget or budget)
            usage = replace(usage, daily_left_usdt=allowance - usage.realized_losses_usdt)
            try:
                if wallet_holdings is not None:
                    if not depth.asks:
                        raise MarketError("В стакане нет цены покупки.")
                    linked: dict[str, Decimal] = defaultdict(Decimal)
                    for position in positions:
                        if position.quantity and (position.venue, position.account) == (scope.venue, scope.account):
                            linked[position.symbol.split("/")[0]] += position.quantity
                    prices = _wallet_asks(db, scope.venue, set(wallet_holdings) - {rules.base}, conversion, now)
                    prices[rules.base] = depth.asks[0][0] / rate
                    usage = usage.with_trading_wallet(base=rules.base, quote=rules.quote, holdings=wallet_holdings,
                                                      linked=linked, ask_usdt=prices)
                spendable, max_risk = envelope(min(budget, first_budget or budget), balance, reserved,
                                                rate, allowance, usage, base=rules.base)
            except MarketError as error:
                coverage = " " + usage.wallet.describe() if usage.wallet.unpriced else ""
                raise PositionError(str(error) + coverage) from None
            model = checked_plan(rules, depth, plan, spendable=spendable, risk=max_risk)
            existing = db.execute("""
                SELECT value_usdt,risk_usdt,native_value FROM signal_size_reservations
                WHERE route=? AND signal=? AND venue=? AND account=?
            """, (self.route, signal, scope.venue, scope.account)).fetchone()
            exposure = (model.notional_with_cost / rate, model.stressed_loss / rate, model.notional_with_cost)
            if existing is not None:
                previous = reservation_exposure(Decimal(existing["value_usdt"]), Decimal(existing["risk_usdt"]),
                                                Decimal(existing["native_value"]), rate)
                exposure = tuple(max(old, current) for old, current in zip(previous, exposure, strict=True))
                if (exposure[0] > spendable / rate or exposure[1] > max_risk / rate or exposure[2] > spendable):
                    raise PositionError("Прежний резерв этой карточки превышает текущий лимит. "
                                        "Дождись его окончания или отметь карточку пропущенной.")
            db.execute("""
                INSERT OR REPLACE INTO signal_size_reservations
                (route,signal,session,quote,value_usdt,risk_usdt,native_value,expires_at,venue,account)
                VALUES(?,?,?,?,?,?,?,?,?,?)
            """, (self.route, signal, session.id, rules.quote, *map(str, exposure),
                  card["expires_at"], scope.venue, scope.account))
            db.execute("DELETE FROM signal_owner_skips WHERE route=? AND signal=?", (self.route, signal))
            return model, self.risk.save_plan(db, self.route, signal, model, now), usage

    def _risk_usage(self, db, scope, positions, pending, holds, conversion, now, *, event_id=None) -> RiskUsage:
        same_event = {row[0] for row in db.execute(
            "SELECT id FROM live_setups WHERE venue=? AND event_id=?", (scope.venue, event_id),
        )} if event_id else set()
        event_cost = _ZERO
        realized = open_risk = _ZERO
        committed = pending_risk = _ZERO
        by_base: dict[str, Decimal] = defaultdict(Decimal)
        by_quote: dict[str, Decimal] = defaultdict(Decimal)
        for hold in holds:
            value, risk, native = reservation_exposure(
                Decimal(hold["value_usdt"]), Decimal(hold["risk_usdt"]), Decimal(hold["native_value"]),
                conversion.get(hold["quote"]),
            )
            committed += value
            pending_risk += risk
            if hold["quote"] != "USDT":
                by_quote[hold["quote"]] += native
            if hold["symbol"]:
                by_base[hold["symbol"].split("/")[0]] += value
            if hold["signal"] in same_event:
                event_cost += value
        day = moscow_day_start(now)
        has_exposure = any(position.venue == scope.venue and position.account == scope.account
                           and position.quantity for position in positions)
        identity = (self.route, scope.venue, scope.account)
        sync = db.execute("""
            SELECT last_success,matched,total FROM execution_sync WHERE route=? AND venue=? AND account=?
        """, identity).fetchone()
        if has_unresolved_purchase(db, *identity):
            raise PositionError("Есть неподтверждённая покупка. Проверь /positions до расчёта объёма.")
        if has_unresolved_sale(db, *identity):
            raise PositionError("Сначала подтверди, к какой сделке относится обнаруженная продажа.")
        if not has_exposure and sync is not None and sync["matched"] != sync["total"]:
            raise PositionError("Сверка исполнений неполна. Объём временно недоступен.")
        if has_exposure and (sync is None or not execution_sync_is_fresh(sync["last_success"], as_of=now)
                             or sync["total"] <= 0 or sync["matched"] != sync["total"]):
            raise PositionError("Сверка открытых позиций неполна. Объём временно недоступен.")
        for position in positions:
            if position.venue != scope.venue or (position.closed_at is not None and position.closed_at < day):
                continue
            if position.account != scope.account:
                if not position.account.startswith("uid:"):
                    raise PositionError("Сначала подтверди аккаунт, к которому привязаны прежние сделки.")
                continue
            base, quote = position.symbol.split("/")
            actual = self.ledger.valuation(self.route, position, db=db)
            if quote not in conversion or actual.open_cost is None or actual.missing_fees:
                raise PositionError("Себестоимость открытых или недавних исполнений пока не подтверждена.")
            realized += sum((max(-flow.value, _ZERO) for flow in actual.flows if flow.stamp >= day), _ZERO) / conversion[quote]
            if position.quantity:
                levels = self._levels(position.signal, db=db)
                if levels is None:
                    raise PositionError("Для открытой позиции не найдены подтверждённые уровни.")
                exposure = actual.open_cost / conversion[quote]
                committed += exposure
                by_base[base] += exposure
                if position.signal in same_event:
                    event_cost += exposure
                open_risk += max(actual.open_cost - position.quantity * levels["stop"]
                                 * (_ONE - levels["fee_rate"]), _ZERO) / conversion[quote]
        for link in pending:
            if (link.venue, link.account) != (scope.venue, scope.account):
                continue
            if (not execution_sync_is_fresh(link.observed_at, as_of=now)
                    or link.executed != link.recorded_quantity or link.remaining is None):
                raise PositionError("Сверка ордеров устарела или неполна. Объём временно недоступен.")
            if link.side != "buy" or not link.remaining:
                continue
            base, quote = link.symbol.split("/")
            levels = self.risk.shown_levels(db, self.route, link.signal)
            if levels is None or quote not in conversion or link.remaining + link.recorded_quantity > levels["quantity"]:
                raise PositionError("Остаток ордера покупки требует сверки.")
            if link.limit_price is None or link.limit_price > levels["price"]:
                raise PositionError("Проверь цену открытого ордера покупки.")
            cost = levels["price"] * (_ONE + levels["fee_rate"])
            exit_value = levels["stop"] * (_ONE - levels["fee_rate"])
            pending_risk += link.remaining * (cost - exit_value) / conversion[quote]
            exposure = link.remaining * cost / conversion[quote]
            if quote != "USDT":
                by_quote[quote] += link.remaining * cost
            committed += exposure
            by_base[base] += exposure
            if link.signal in same_event:
                event_cost += exposure
        return RiskUsage(committed, open_risk, pending_risk, realized, tuple(sorted(by_base.items())), event_cost,
                         committed_by_quote=tuple(sorted(by_quote.items())))

    def _levels(self, signal: str, *, db: Connection) -> dict[str, Decimal] | None:
        if levels := self.risk.shown_levels(db, self.route, signal):
            return levels
        card = self._card(signal, db=db)
        if card is None:
            return None
        plan = card["plan"]
        levels = {key: _decimal(plan[key]) for key in ("stop", "tp1", "tp2", "entry_max", "fee_rate")}
        levels["fee_rate"] += _decimal(plan["extra_cost_per_side"])
        return levels

    async def _order_action(self, card: dict, action: str, order: str | None) -> PositionReply:
        side = "buy" if action == "b" else "sell"
        venue, symbol, signal = card["venue"], card["symbol"], card["id"]
        reader = self.readers.get(venue)
        if reader is None:
            if venue not in SUPPORTED_EXCHANGES:
                return PositionReply(f"{venue.upper()} подключена для публичных данных. Сверка ордеров недоступна.")
            return PositionReply(f"Подключи Read для {venue.upper()}, чтобы связать исполнение.")
        account = self.ledger.verify_account(await reader.verified_account())
        position = self.ledger.get(self.route, signal)
        if side == "sell" and (position is None or position.account != account):
            return PositionReply("Сначала привяжи покупку на том же аккаунте.")
        if side == "buy" and position is not None:
            return PositionReply(self._position_line(position))
        start = self._fill_boundary(card)
        if order is not None:
            rows, state = await asyncio.gather(
                reader.read(symbol, start=start, order=order), reader.order_state(symbol, order),
            )
            fills = [fill for fill in rows if fill.side == side and fill.order == order and fill.stamp >= start]

            def bound(db: Connection, placed: Position) -> None:
                if side == "buy":
                    db.execute("""
                        UPDATE unlinked_buys SET state='linked'
                        WHERE route=? AND venue=? AND account=? AND symbol=? AND order_id=? AND state='pending'
                    """, (self.route, venue, account, symbol, order))
                    db.execute("""
                        UPDATE trade_notices SET state='superseded'
                        WHERE route=? AND identity=? AND state IN ('pending','prepared')
                    """, (self.route, f"purchase:{venue}:{account}:{symbol}:{order}"))
                self._closed(db, placed)

            placed = self.ledger.bind(self.route, signal, card["session_id"], venue, symbol, account, side,
                                      fills, start=start, order_state=state, on_change=bound)
            late = " · покупка исполнена после срока карточки" if side == "buy" and fills[0].stamp >= card["expires_at"] else ""
            self.marks.pop(signal, None)
            return PositionReply("Исполнение связано. " + self._live_position_line(placed) + late)
        rows = await reader.read(symbol, start=start)
        unknown = self.ledger.unlinked_orders(venue, symbol, account, (fill.order for fill in rows))
        grouped: dict[str, list[Fill]] = defaultdict(list)
        for fill in rows:
            if fill.side == side and fill.stamp >= start and fill.order in unknown:
                grouped[fill.order].append(fill)
        if not grouped:
            return PositionReply("Подтверждённых биржей исполнений для этой карточки пока нет.")
        choices = []
        ranked = sorted(grouped.items(), key=lambda item: max(fill.stamp for fill in item[1]), reverse=True)
        for order_id, fills in ranked[:4]:
            amount = sum((fill.quantity for fill in fills), _ZERO)
            choices.append((f"№{order_id} · {_fixed(amount)} {symbol.split('/')[0]}", f"ps:{action}:{signal}:{order_id}"))
        kind = "покупки" if side == "buy" else "продажи"
        return PositionReply(f"{symbol} · {venue.upper()}. Какой ордер {kind} относится к карточке?", tuple(choices))

    @staticmethod
    def _position_line(position: Position) -> str:
        currency = position.symbol.split("/")[1]
        if position.realized is not None:
            pnl = f"{position.realized:+.8g} {currency}"
        else:
            fees = ", ".join(f"{_short(amount)} {asset}" for asset, amount in position.fees)
            pnl = f"недоступен · комиссии {fees}" if fees else "недоступен"
        state = f"остаток {_fixed(position.quantity)}" if position.quantity else "закрыта"
        return f"{position.symbol} · {position.venue.upper()} · {state} · PnL {pnl}"

    def _live_position_line(self, position: Position) -> str:
        valuation = self.ledger.valuation(self.route, position)
        body = self._position_line(position)
        if position.realized is None and valuation.realized is not None:
            label = f"оценка PnL с конвертацией комиссии {valuation.realized:+.8g} {valuation.currency}"
            body = body.partition(" · PnL ")[0] + f" · {label}"
        if (mark := self.marks.get(position.signal)) and 0 <= time.time() - mark[0] <= DEFAULT_QUOTE_MAX_AGE:
            body += f" · оценка открытого PnL {mark[1]:+.8g} {position.symbol.split('/')[1]}"
        return body

    def report(self, session: Session) -> str:
        return self._statistics(venue=session.venue, session=session)

    def window_report(self, session: Session, *, as_of: float) -> str:
        return session_window_report(
            self.ledger, self.route, session=session, as_of=as_of, marks=self.marks,
            read_configured=session.venue in self.readers,
        )

    def _statistics(self, *, venue: str | None, session: Session | None = None) -> str:
        return position_statistics(self.ledger, self.route, venue=venue, session=session,
                                   as_of=time.time(), marks=self.marks)

    def _position_notice_exists(self, signal: str, kind: str, *, db: Connection) -> bool:
        if db.execute("SELECT 1 FROM trade_notices WHERE route=? AND identity=?",
                      (self.route, f"position:{signal}:{kind}")).fetchone():
            return True
        prior = db.execute("SELECT 1 FROM sqlite_master WHERE name='signal_position_notices'").fetchone()
        return bool(prior and db.execute("""
            SELECT 1 FROM signal_position_notices WHERE route=? AND signal=? AND kind=?
        """, (self.route, signal, kind)).fetchone())

    def _queue_position(self, position: Position, kind: str, text: str, *, db: Connection,
                        choices: tuple[tuple[str, str], ...] = (),
                        exit_quote: tuple[Decimal, float] | None = None,
                        first_fill_at: float | None = None) -> None:
        card = self._card(position.signal, db=db)
        if card is None or self._position_notice_exists(position.signal, kind, db=db):
            return
        detected = time.time()
        payload = {"text": text, "reply_to": card["telegram_message_id"], "choices": choices}
        if first_fill_at is not None:
            payload.update(detected_signal=position.signal, detected_at=detected, first_fill_at=first_fill_at)
        if exit_quote is not None:
            price, stamp = exit_quote
            payload.update(exit_signal=position.signal, exit_level=kind, exit_reference_bid=str(price),
                           exit_quote_at=stamp, detected_signal=position.signal, detected_at=detected)
        self.notices.enqueue(self.route, f"position:{position.signal}:{kind}", payload, as_of=detected, db=db)

    def _closed(self, db: Connection, position: Position) -> None:
        if position.closed_at is not None and not self.ledger.linked_orders(
            self.route, position.signal, pending_only=True, db=db,
        ):
            self._queue_position(position, "closed", self._position_line(position), db=db)

    async def _value_fees(self, position: Position) -> None:
        converter = self.fx.get(position.venue)
        if converter is None:
            return
        for fee in self.ledger.valuation(self.route, position).missing_fees[:4]:
            try:
                rate = await converter.historical_rate(fee.asset, fee.currency, fee.stamp)
                self.ledger.set_fee_rate(self.route, position, fee.fill_id, rate)
            except (TimeoutError, MarketError, PositionError):
                continue

    async def _sync_order(self, reader: VenueReader, link: OrderLink) -> bool:
        card = self._card(link.signal)
        if card is None:
            return False
        start = self._fill_boundary(card)
        try:
            async with asyncio.timeout(12):
                state = await reader.order_state(link.symbol, link.order)
                if (not execution_sync_is_fresh(state.observed_at, as_of=time.time())
                        or state.executed is None or state.executed < link.recorded_quantity):
                    return False
                fills = []
                if link.executed != state.executed or link.recorded_quantity != state.executed or link.start is None:
                    fills = await reader.read_link(link, start=start, incremental=link.start is not None)
                    new_qty = self._read_quantity(link, fills)
                    if state.executed is not None and new_qty != state.executed and link.start is not None:
                        fills = await reader.read_link(link, start=start, incremental=False)
                self.ledger.refresh(link, fills, state, start=start, on_change=self._closed)
                if fills:
                    self.marks.pop(link.signal, None)
                updated = next(row for row in self.ledger.linked_orders(self.route, link.signal) if row.order == link.order)
                return updated.executed == updated.recorded_quantity and updated.remaining is not None
        except (TimeoutError, FillHistoryUnavailable, PositionError):
            return False

    def _read_quantity(self, link: OrderLink, fills: list[Fill]) -> Decimal:
        known = {row["billId"] for row in self.ledger.records(self.route, link.signal) if row["ordId"] == link.order}
        return link.recorded_quantity + sum((fill.quantity for fill in fills if fill.id not in known), _ZERO)

    @staticmethod
    def _fill_boundary(card: dict) -> float:
        return max(float(card["issued_at"]), float(card["delivered_at"] or card["issued_at"]))

    def _recent_purchase_cards(self, venue: str, account: str, now: float) -> dict[str, list[dict]]:
        cards: dict[str, list[dict]] = defaultdict(list)
        with closing(self.ledger.connect()) as db, db:
            rows = db.execute("""
                SELECT s.id
                FROM live_setups s JOIN telegram_deliveries d ON d.signal_id=s.id
                JOIN purchase_monitor m ON m.route=d.route AND m.venue=s.venue
                LEFT JOIN purchase_coverage c ON c.route=d.route AND c.signal=s.id
                WHERE s.venue=? AND d.route=? AND d.state='sent' AND d.sent_at<=?
                  AND s.status IN ('active','expired') AND s.expires_at>m.since AND s.expires_at>d.sent_at
                  AND (c.account IS NULL OR c.account=?)
                  AND (c.through IS NULL OR c.through<s.expires_at+?)
                  AND NOT EXISTS (
                      SELECT 1 FROM signal_owner_skips k WHERE k.route=d.route AND k.signal=s.id
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM signal_positions p WHERE p.route=d.route AND p.signal=s.id
                  )
                ORDER BY d.sent_at,s.id
            """, (venue, self.route, now, account, _PURCHASE_DISCOVERY_GRACE)).fetchall()
            for row in rows:
                db.execute("INSERT OR IGNORE INTO purchase_coverage(route,signal,account) VALUES(?,?,?)",
                           (self.route, row["id"], account))
                if card := self._card(row["id"], db=db):
                    cards[card["symbol"]].append(card)
        return cards

    @staticmethod
    def _purchase_in_entry_range(card: dict, first: Fill) -> bool:
        try:
            low = Decimal(str(card["plan"]["entry_min"]))
            high = Decimal(str(card["plan"]["entry_max"]))
            return low.is_finite() and high.is_finite() and 0 < low <= first.price <= high
        except (KeyError, DecimalException):
            return False

    def _purchase_windows(self, cards: list[dict], now: float) -> list[list[dict]]:
        """Isolate disjoint old history without separating overlapping candidate cards."""
        windows: list[list[dict]] = []
        limit = previous_end = 0.0
        for card in sorted(cards, key=self._fill_boundary):
            start = self._fill_boundary(card)
            end = min(now, card["expires_at"] + _PURCHASE_DISCOVERY_GRACE)
            if not windows or (end > limit and start >= previous_end):
                windows.append([])
                limit = start + _PURCHASE_HISTORY_WINDOW
            windows[-1].append(card)
            previous_end = max(previous_end, end)
        return windows

    async def _find_buys(
        self, reader: VenueReader, venue: str, account: str, symbol: str, cards: list[dict], now: float,
    ) -> bool:
        # Retry expired cards until the entire discovery interval has been read.
        # Keep each query inside the exchange limit even after a long outage.
        start = min(self._fill_boundary(card) for card in cards)
        requested = min(now, max(card["expires_at"] for card in cards) + _PURCHASE_DISCOVERY_GRACE)
        end = min(start + _PURCHASE_HISTORY_WINDOW, requested)
        batch = [card for card in cards if self._fill_boundary(card) <= end]
        caught_up = end == requested
        cards = batch
        try:
            async with asyncio.timeout(10):
                rows = await reader.read(symbol, start=start, end=end)
        except (TimeoutError, FillHistoryUnavailable):
            return False
        orders: dict[str, list[Fill]] = defaultdict(list)
        for fill in rows:
            if fill.side == "buy" and start <= fill.stamp <= end:
                orders[fill.order].append(fill)
        unknown = self.ledger.unlinked_orders(venue, symbol, account, orders)
        key = (self.route, venue, account, symbol)
        with closing(self.ledger.connect()) as db:
            unknown.difference_update(row[0] for row in db.execute("""
                SELECT order_id FROM unlinked_buys
                WHERE route=? AND venue=? AND account=? AND symbol=? AND state='ignored'
            """, key))
        matches = {}
        unresolved: Counter[str] = Counter()
        for order in sorted(unknown):
            fills = sorted(orders[order], key=lambda fill: (fill.stamp, int(fill.id)))
            first = fills[0]
            eligible = [card for card in cards
                        if self._fill_boundary(card) <= first.stamp < card["expires_at"] + _PURCHASE_DISCOVERY_GRACE]
            if not eligible:
                continue
            try:
                async with asyncio.timeout(8):
                    state = await reader.order_state(symbol, order)
            except (TimeoutError, FillHistoryUnavailable):
                unresolved.update(card["id"] for card in eligible)
                continue
            if ((state.order, state.side) != (order, "buy")
                    or not execution_sync_is_fresh(state.observed_at, as_of=time.time())):
                unresolved.update(card["id"] for card in eligible)
                continue
            eligible = [card for card in eligible
                        if (state.created_at is None and first.stamp < card["expires_at"])
                        or (state.created_at is not None and self._fill_boundary(card) <= state.created_at
                            <= first.stamp and state.created_at < card["expires_at"])]
            if eligible:
                matches[order] = (fills, eligible, state)

        uses = Counter(card["id"] for _, eligible, _ in matches.values() for card in eligible)
        for order, (fills, eligible, state) in matches.items():
            card = eligible[0]
            notice_id = f"purchase:{venue}:{account}:{symbol}:{order}"
            quantity = sum((fill.quantity for fill in fills), _ZERO)
            if any(unresolved[item["id"]] or min(now, item["expires_at"] + _PURCHASE_DISCOVERY_GRACE) > end
                   for item in eligible):
                continue
            if (len(eligible) == 1 and uses[card["id"]] == 1 and state.created_at is not None
                    and fills[0].stamp < card["expires_at"] and state.executed == quantity
                    and self._purchase_in_entry_range(card, fills[0])):
                def notify(db: Connection, position: Position, notice_id: str = notice_id,
                           first_fill_at: float = fills[0].stamp) -> None:
                    if db.execute("SELECT 1 FROM signal_owner_skips WHERE route=? AND signal=?",
                                  (self.route, position.signal)).fetchone():
                        raise PositionError("Карточка отмечена как пропущенная.")
                    status = db.execute("SELECT status FROM live_setups WHERE id=?", (position.signal,)).fetchone()
                    if status is None or status["status"] not in ("active", "expired"):
                        raise PositionError("Карточка отозвана.")
                    if db.execute("SELECT 1 FROM trade_notices WHERE route=? AND identity=?",
                                  (self.route, notice_id)).fetchone():
                        raise PositionError("Покупка ждёт подтверждения.")
                    base, quote = position.symbol.split("/")
                    self._queue_position(position, "opened",
                                         f"Вижу покупку {position.symbol} на {position.venue.upper()} · "
                                         f"{_fixed(position.quantity)} {base} по {_fixed(position.entry_price)} {quote}. "
                                         "Она совпала с сигналом. Жду продажу.", db=db, first_fill_at=first_fill_at)

                try:
                    self.ledger.bind(self.route, card["id"], card["session_id"], venue, symbol, account, "buy",
                                     fills, start=self._fill_boundary(card), order_state=state, on_change=notify)
                    self.marks.pop(card["id"], None)
                    continue
                except PositionError:
                    pass

            choices = tuple((f"К сигналу {candidate['id'][:6]}", f"ps:b:{candidate['id']}:{order}")
                            for candidate in eligible[:4])
            with closing(self.ledger.connect()) as db, db:
                # A manual response may have won the race while the exchange lookup was pending.
                db.execute("BEGIN IMMEDIATE")
                if db.execute("""
                    SELECT 1 FROM signal_order_links WHERE venue=? AND account=? AND symbol=? AND order_id=?
                    UNION ALL
                    SELECT 1 FROM unlinked_buys WHERE route=? AND venue=? AND account=? AND symbol=?
                    AND order_id=? AND state='ignored' LIMIT 1
                """, (venue, account, symbol, order, *key, order)).fetchone():
                    continue
                db.executemany("INSERT OR IGNORE INTO unlinked_buys VALUES(?,?,?,?,?,?,'pending')",
                               ((*key, order, item["id"]) for item in eligible))
                self.notices.enqueue(self.route, notice_id, {
                    "text": (f"Вижу покупку {symbol} на {venue.upper()}, ордер №{order}. Она относится к сигналу? "
                             "Если это другая покупка, открой /positions."),
                    "reply_to": card["telegram_message_id"], "choices": choices,
                }, as_of=now, db=db)

        if unresolved:
            return False
        with closing(self.ledger.connect()) as db, db:
            db.executemany("""
                UPDATE purchase_coverage SET through=MAX(COALESCE(through,0),?)
                WHERE route=? AND signal=? AND account=?
            """, ((end, self.route, card["id"], account) for card in cards))
        return caught_up

    async def _find_sales(self, reader: VenueReader, positions: list[Position]) -> bool:
        first = positions[0]
        cards = []
        for position in positions:
            card = self._card(position.signal)
            fills = self.ledger.records(self.route, position.signal)
            if card and fills:
                first_buy = min(int(fill["fillTime"]) / 1000 for fill in fills if fill["side"] == "buy")
                cards.append((position, max(first_buy, self._fill_boundary(card))))
        if not cards:
            return False
        checked = time.time()
        oldest = min(boundary for _, boundary in cards)
        key = (self.route, first.venue, first.account, first.symbol)
        with closing(self.ledger.connect()) as db:
            cursor = db.execute("""
                SELECT next_from,coverage_from FROM execution_sale_cursors
                WHERE route=? AND venue=? AND account=? AND symbol=?
            """, key).fetchone()
        # Exchange history is finite. Advance in bounded, overlapping windows.
        earliest = checked - 88 * 86400
        covered_from = cursor["coverage_from"] if cursor and cursor["coverage_from"] is not None else oldest
        start = max(oldest, cursor["next_from"] - 5 if cursor else oldest)
        if start < earliest or oldest < covered_from <= start and oldest >= earliest:
            start = max(oldest, earliest)
            covered_from = start
        end = min(checked, start + 23 * 3600)
        try:
            async with asyncio.timeout(10):
                rows = await reader.read(first.symbol, start=start, end=end)
        except (TimeoutError, FillHistoryUnavailable):
            return False
        linked = self.ledger.unlinked_orders(first.venue, first.symbol, first.account,
                                             (row.order for row in rows if row.side == "sell"))
        sales: dict[str, float] = {}
        for row in rows:
            if row.side == "sell" and row.order in linked:
                sales[row.order] = min(sales.get(row.order, row.stamp), row.stamp)
        with closing(self.ledger.connect()) as db, db:
            for order, stamp in sales.items():
                candidates = [position for position, boundary in cards if stamp >= boundary]
                if not candidates:
                    continue
                inserted = db.execute("INSERT OR IGNORE INTO unlinked_sales VALUES(?,?,?,?,?,'pending')",
                                      (*key, order)).rowcount
                if not inserted:
                    continue
                choices = tuple(
                    (f"К позиции №{candidate.session} · {candidate.signal[:6]}", f"ps:s:{candidate.signal}:{order}")
                    for candidate in candidates[:5]
                ) + (("Другая сделка", f"ps:i:{candidates[0].signal}:{order}"),)
                text = (f"{first.symbol} · {first.venue.upper()} · обнаружена продажа №{order}. "
                        "Она относится к одной из этих позиций?")
                self._queue_position(candidates[0], f"sale:{order}", text, choices=choices, db=db)
            db.execute("""
                INSERT OR REPLACE INTO execution_sale_cursors
                (route,venue,account,symbol,next_from,coverage_from) VALUES(?,?,?,?,?,?)
            """, (*key, end, covered_from))
        return len(cards) == len(positions) and covered_from <= oldest and end == checked

    async def _verify_last_sale(self, venue: str, account: str, reader: VenueReader, now: float) -> bool | None:
        # Flat portfolios still need evidence for /day and /week. Check an actual
        # terminal order; an idle poll or an identity read alone is insufficient.
        with closing(self.ledger.connect()) as db:
            row = db.execute("""
                SELECT symbol,order_id,recorded_quantity FROM signal_order_links
                WHERE route=? AND venue=? AND account=? AND side='sell' AND reconciled=1
                  AND latest_fill_at BETWEEN ? AND ?
                ORDER BY latest_fill_at DESC LIMIT 1
            """, (self.route, venue, account, moscow_week_start(now), now)).fetchone()
        if row is None:
            return None
        try:
            async with asyncio.timeout(8):
                state = await reader.order_state(row["symbol"], row["order_id"])
        except (TimeoutError, FillHistoryUnavailable):
            return False
        return (state.terminal and state.side == "sell" and state.order == row["order_id"]
                and execution_sync_is_fresh(state.observed_at, as_of=time.time())
                and row["recorded_quantity"] is not None and state.executed == Decimal(row["recorded_quantity"]))

    async def _reconcile_venue(self, venue: str, reader: VenueReader) -> None:
        now = time.time()
        try:
            async with asyncio.timeout(6):
                account = self.ledger.verify_account(await reader.verified_account())
        except (TimeoutError, FillHistoryUnavailable, PositionError):
            old, _, expected = self.sync_health.get(venue, (0.0, 0, 0))
            self.sync_health[venue] = (old, 0, max(1, expected))
            self.balance_checked.pop(venue, None)
            self.purchase_health[venue] = "аккаунт не подтверждён"
            with closing(self.ledger.connect()) as db, db:
                db.execute("UPDATE execution_sync SET checked_at=?,matched=0,total=MAX(1,total) WHERE route=? AND venue=?",
                           (now, self.route, venue))
            return
        limiter = asyncio.Semaphore(4)

        async def purchases(symbol: str, cards: list[dict]) -> bool:
            async with limiter:
                return await self._find_buys(reader, venue, account, symbol, cards, now)

        # Discover purchases before reconciling so new positions can be checked for subsequent sales.
        candidates = self._recent_purchase_cards(venue, account, now)
        results = list(await asyncio.gather(*(purchases(symbol, batch) for symbol, cards in candidates.items()
                                              for batch in reversed(self._purchase_windows(cards, now)))))
        active = [link for link in self.ledger.linked_orders(self.route, pending_only=True)
                  if (link.venue, link.account) == (venue, account)]
        opened = [position for position in self.ledger.open_positions(self.route)
                  if (position.venue, position.account) == (venue, account)]
        if results:
            if all(results):
                signals = {card["id"] for cards in candidates.values() for card in cards}
                added = sum(position.signal in signals for position in opened)
                self.purchase_health[venue] = f"история покупок проверена, новых привязок {added}"
            else:
                self.purchase_health[venue] = f"история покупок неполная, проверено окон {sum(results)}/{len(results)}"
        else:
            self.purchase_health.pop(venue, None)
        groups: dict[str, list[Position]] = defaultdict(list)
        for position in opened:
            groups[position.symbol].append(position)

        async def reconcile(link: OrderLink) -> bool:
            async with limiter:
                return await self._sync_order(reader, link)

        async def discover(positions: list[Position]) -> bool:
            async with limiter:
                return await self._find_sales(reader, positions)

        results.extend(await asyncio.gather(*(reconcile(link) for link in active)))
        results.extend(await asyncio.gather(*(discover(group) for group in groups.values())))
        if not results:
            confirmed = await self._verify_last_sale(venue, account, reader, now)
            if confirmed is not None:
                results.append(confirmed)
        matched, total = sum(results), len(results)
        stamp = time.time()
        with closing(self.ledger.connect()) as db, db:
            if has_unresolved_purchase(db, self.route, venue, account):
                total += 1
            if has_unresolved_sale(db, self.route, venue, account):
                total += 1
            db.execute("""
                INSERT INTO execution_sync VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(route,venue,account) DO UPDATE SET checked_at=excluded.checked_at,
                last_success=COALESCE(excluded.last_success,execution_sync.last_success),
                matched=excluded.matched,total=excluded.total
            """, (self.route, venue, account, stamp, now if total and matched == total else None, matched, total))
            shown = db.execute("SELECT last_success FROM execution_sync WHERE route=? AND venue=? AND account=?",
                               (self.route, venue, account)).fetchone()
        self.sync_health[venue] = (shown[0] or 0.0, matched, total)
        # A final fill can be confirmed before its historical fee currency has a usable mark.
        for position in self.ledger.positions(self.route, venue=venue):
            if position.account == account and (position.closed_at is None or position.closed_at >= moscow_week_start(now)):
                try:
                    async with asyncio.timeout(4):
                        await self._value_fees(position)
                except TimeoutError:
                    continue

    async def reconcile_forever(self) -> None:
        while True:
            try:
                await asyncio.gather(*(self._reconcile_venue(venue, reader) for venue, reader in self.readers.items()))
            except OperationalError:
                for venue in self.readers:
                    self.sync_health.pop(venue, None)
                    self.purchase_health.pop(venue, None)
            await asyncio.sleep(25)

    async def _mark_position(self, position: Position, market: Market, fee: Decimal) -> None:
        try:
            async with asyncio.timeout(4):
                depth = await market.depth(position.symbol)
            if ((depth.venue, depth.symbol) != (position.venue, position.symbol)
                    or (depth.source_at is not None and not depth.observed_at <= depth.source_at <= time.time())):
                return
            executed = depth.execution(position.quantity, side="sell")
            current = self.ledger.get(self.route, position.signal)
            if current is None or current.quantity != position.quantity:
                return
            fills = self.ledger.records(self.route, position.signal)
            if any(int(fill["fillTime"]) / 1000 > depth.observed_at for fill in fills):
                return
            cost = self.ledger.valuation(self.route, current).open_cost
            proceeds = executed.average_price * position.quantity * (_ONE - fee)
            if not proceeds.is_finite() or proceeds <= _ZERO:
                return
            with closing(self.ledger.connect()) as db, db:
                record_depth_mark(db, self.route, position, observed_at=depth.observed_at,
                                  source_at=depth.source_at, proceeds=proceeds)
                record_session_window_mark(db, self.route, position, observed_at=depth.observed_at,
                                           source_at=depth.source_at, proceeds=proceeds)
            if cost is not None:
                self.marks[position.signal] = (depth.observed_at, proceeds - cost)
        except (TimeoutError, MarketError):
            return

    async def watch_prices(self) -> None:
        while True:
            try:
                await self._watch_prices_once()
            except OperationalError:
                pass
            await asyncio.sleep(5)

    async def _watch_prices_once(self) -> None:
        opened = self.ledger.open_positions(self.route)
        eligible = {position.signal for position in opened}
        self.marks = {signal: mark for signal, mark in self.marks.items() if signal in eligible}
        marks = []
        for venue in {position.venue for position in opened}:
            if (market := self.markets.get(venue)) is None:
                continue
            selected = [position for position in opened if position.venue == venue]
            quotes = await load_fresh_quotes(market, (position.symbol for position in selected))
            with closing(self.ledger.connect()) as db, db:
                db.execute("BEGIN IMMEDIATE")
                for snapshot in selected:
                    if (quote := quotes.get(snapshot.symbol)) is None or not quote.is_fresh():
                        continue
                    # Read again after the network wait. A sale may already have reduced the tracked position.
                    position = self.ledger.get(self.route, snapshot.signal)
                    if position is None or position.closed_at is not None:
                        continue
                    levels = self._levels(position.signal, db=db)
                    if levels is None:
                        continue
                    marks.append((position, market, levels["fee_rate"]))
                    price = _decimal(quote.bid)
                    if price <= levels["stop"]:
                        kind = "stop"
                    elif price >= levels["tp2"]:
                        kind = "tp2"
                    elif price >= levels["tp1"] and not self._position_notice_exists(position.signal, "tp2", db=db):
                        kind = "tp1"
                    else:
                        continue
                    if self._position_notice_exists(position.signal, kind, db=db):
                        continue
                    fills = self.ledger.records(self.route, position.signal, db=db)
                    if any(int(fill["fillTime"]) / 1000 > quote.observed_at for fill in fills):
                        continue
                    if kind != "tp1":
                        superseded = ("tp1", "tp2") if kind == "stop" else ("tp1",)
                        db.executemany("""
                            UPDATE trade_notices SET state='superseded' WHERE route=? AND identity=?
                            AND state IN ('pending','prepared')
                        """, ((self.route, f"position:{position.signal}:{target}") for target in superseded))
                    text = self._exit_notice_text(position, kind, price, levels, fills)
                    stamp = datetime.fromtimestamp(quote.observed_at, UTC).strftime("%H:%M:%S")
                    source = "с меткой биржи" if quote.source_at is not None else "по времени запроса"
                    text += f" Снимок {stamp} UTC, {source}."
                    if _decimal(quote.bid_size) >= position.quantity:
                        estimate = price * position.quantity * (_ONE - levels["fee_rate"])
                        text += (f" На лучшей цене объёма хватало на весь остаток, оценка после комиссии "
                                 f"≈{_short(estimate)} {position.symbol.split('/')[1]}.")
                    else:
                        text += " На лучшей цене не хватало объёма на весь остаток."
                    text += " Это оповещение. Ордер не выставлен, цена исполнения может измениться."
                    self._queue_position(position, kind, text, db=db, exit_quote=(price, quote.observed_at))
        await asyncio.gather(*(self._mark_position(position, market, rate) for position, market, rate in marks))

    @staticmethod
    def _exit_notice_text(
        position: Position, kind: str, price: Decimal, levels: Mapping[str, Decimal], fills: list[dict],
    ) -> str:
        base, quote = position.symbol.split("/")
        label = {"stop": "Стоп", "tp1": "Первая цель", "tp2": "Вторая цель"}[kind]
        remaining = f"{_fixed(position.quantity)} {base}"
        text = (f"{position.symbol} · {position.venue.upper()} · {label} {_fixed(levels[kind])} {quote}. "
                f"Лучшая цена в стакане для продажи {_fixed(price)} {quote}. "
                f"Подтверждённый остаток позиции {remaining}.")
        if kind != "tp1":
            return f"{text} Проверь ручную продажу остатка {remaining}."
        if "tp1_quantity" not in levels or "quantity" not in levels:
            return f"{text} Проверь ручную продажу части позиции. Точный объём первой цели недоступен."
        sales = (Fill.from_record(row) for row in fills if row["side"] == "sell")
        sold = sum((fill.quantity - (fill.fee if fill.fee_currency == base else _ZERO) for fill in sales), _ZERO)
        first = levels["tp1_quantity"]
        if position.quantity + sold != levels["quantity"] or not _ZERO < first < levels["quantity"]:
            return f"{text} Проверь ручную продажу части позиции. Точный объём первой цели недоступен."
        if sold >= first:
            return f"{text} Объём первой цели уже покрыт подтверждёнными продажами."
        return f"{text} По плану осталось продать {_fixed(first - sold)} {base} на первой цели."

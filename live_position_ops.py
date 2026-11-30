"""Refresh owner signal cards and reconcile their manually traded positions."""

import asyncio
import json
import re
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from decimal import Decimal, DecimalException

from live_execution_ledger import (
    MAX_OPEN_POSITIONS,
    ExecutionLedger,
    Fill,
    Position,
    PositionError,
)
from live_session import Session, SessionJournal
from live_session_pnl import FillHistoryUnavailable
from live_venue_readers import VenueReader
from market import InstrumentRules, Market, MarketError, OrderBook
from market_evidence import load_fresh_quotes
from strategies import MAX_POSITION_FRACTION, RISK_PER_TRADE

_ACTION = re.compile(r"ps:([rbs]):([a-f0-9]{32})(?::([0-9]{1,24}))?")
_ZERO = Decimal(0)
_ONE = Decimal(1)


@dataclass(frozen=True)
class PositionReply:
    text: str
    choices: tuple[tuple[str, str], ...] = ()
    reply_to: int | None = None


def _decimal(value) -> Decimal:
    return Decimal(str(value))


def _short(value: Decimal) -> str:
    return f"{value:.8g}"


def _fixed(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _grid(price, rules: InstrumentRules) -> Decimal:
    return (_decimal(price) // rules.tick_size) * rules.tick_size


def _modeled_size(
    rules: InstrumentRules, depth: OrderBook, plan: dict, *, spendable: Decimal, risk: Decimal,
) -> tuple[Decimal, Decimal, Decimal]:
    if (depth.venue, depth.symbol) != (rules.venue, rules.symbol) or not depth.asks:
        raise MarketError("Order book market mismatch")
    best = depth.asks[0][0]
    ceiling = _decimal(plan["entry_max"])
    if not _decimal(plan["entry_min"]) <= best <= ceiling:
        raise MarketError("Current ask outside signal range")
    fee = _decimal(plan["fee_rate"]) + _decimal(plan["extra_cost_per_side"])
    limit = _grid(ceiling, rules)
    stop, first_target, second_target = (_grid(plan[level], rules) for level in ("stop", "tp1", "tp2"))
    if not stop < limit < first_target <= second_target:
        raise MarketError("Limits collide after exchange rounding")
    unit_cost = limit * (_ONE + fee)
    unit_loss = unit_cost - stop * (_ONE - fee)
    if min(unit_cost, unit_loss, spendable, risk) <= 0:
        raise MarketError("Order sizing budget unavailable")
    supply = sum((size for price, size in depth.asks if price <= limit), _ZERO)
    sell_depth = sum((size for _, size in depth.bids), _ZERO)
    quantity = min(spendable / unit_cost, risk / unit_loss, supply, sell_depth)
    if rules.max_quantity is not None:
        quantity = min(quantity, rules.max_quantity)
    if rules.max_notional is not None:
        quantity = min(quantity, rules.max_notional / limit)
    limit, quantity = rules.align_limit(limit, quantity)
    execution = depth.execution(quantity, side="buy")
    depth.execution(quantity, side="sell")
    if execution.worst_price > limit:
        raise MarketError("Expected execution exceeds limit")
    rules.align_limit(stop, quantity)
    first_quantity = ((quantity / 2) // rules.quantity_step) * rules.quantity_step
    rules.align_limit(first_target, first_quantity)
    rules.align_limit(second_target, quantity - first_quantity)
    return limit, quantity, execution.average_price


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
        self.source_health: dict[str, str] = {}
        self.catalog_health: dict[str, str] = {}
        with closing(self.ledger.connect()) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS signal_position_notices (
                    route TEXT NOT NULL, signal TEXT NOT NULL, kind TEXT NOT NULL,
                    PRIMARY KEY(route,signal,kind)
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

    def _card(self, signal_id: str, message_id: int | None = None) -> dict | None:
        with closing(self.ledger.connect()) as db:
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
        if self.catalog_health:
            lines.append("Каталоги · " + ", ".join(
                f"{venue.upper()} {state}" for venue, state in sorted(self.catalog_health.items())
            ))
        if rows:
            lines.append("Недоступные ленты · " + ", ".join(rows))
        elif self.source_health:
            lines.append("Проверенные новостные ленты доступны.")
        return "\n".join(lines)

    async def callback(self, data: object, message_id: int | None) -> PositionReply | None:
        match = _ACTION.fullmatch(data) if isinstance(data, str) else None
        if match is None:
            return None
        action, signal, order = match.groups()
        card = self._card(signal, message_id if order is None else None)
        if card is None:
            return PositionReply("Карточка этой сессии не найдена.")
        try:
            async with asyncio.timeout(8):
                reply = (PositionReply(await self._recheck(card)) if action == "r"
                         else await self._order_action(card, action, order))
        except (TimeoutError, FillHistoryUnavailable):
            reply = PositionReply("Биржа пока не подтвердила данные. Попробуй ещё раз.")
        except PositionError as error:
            reply = PositionReply(str(error))
        except (MarketError, DecimalException):
            reply = PositionReply("Вход сейчас не подтверждён по цене, глубине или правилам этой пары.")
        return replace(reply, reply_to=card["telegram_message_id"])

    async def command(self, text: str) -> PositionReply | None:
        words = text.strip().split()
        if not words:
            return None
        command = words[0].casefold()
        if command == "/positions":
            opened = self.ledger.open_positions(self.route)
            return PositionReply("\n".join(self._position_line(position) for position in opened)
                                 or "Связанных открытых позиций пока нет.")
        if command == "/stats":
            venue = words[1].casefold() if len(words) == 2 else None
            if venue is None:
                session = self.sessions.reportable(self.route, as_of=time.time())
                venue = session.venue if session is not None else None
            if venue is None or venue not in self.markets:
                return PositionReply("Укажи площадку. Например, /stats OKX.")
            return PositionReply(f"📊 {venue.upper()}\n" + self._statistics(venue=venue))
        if command in {"/buy_id", "/sell_id"}:
            if len(words) != 3:
                return PositionReply(f"Формат {command} ID_карточки ID_ордера.")
            action = "b" if command == "/buy_id" else "s"
            return await self.callback(f"ps:{action}:{words[1]}:{words[2]}", None) or PositionReply(
                "Проверь ID карточки и ордера.",
            )
        return None

    async def _quote_per_usdt(self, market: Market, quote: str) -> Decimal:
        if quote == "USDT":
            return _ONE
        try:
            return _ONE / _decimal((await market.quote(f"{quote}/USDT")).ask)
        except MarketError:
            return _decimal((await market.quote(f"USDT/{quote}")).bid)

    async def _recheck(self, card: dict) -> str:
        venue, symbol, plan = card["venue"], card["symbol"], card["plan"]
        active = self.sessions.active(self.route, as_of=time.time())
        if active is None or active.id != card["session_id"] or not self.is_current(card, time.time()):
            return "Вход по этой карточке истёк. Пятница продолжает искать свежие сигналы в активной сессии."
        market = self.markets[venue]
        rules = await market.instrument_rules(symbol)
        initial = dict(active.starting_holdings or ())
        ownership = ""
        if rules.base in initial:
            quantity = initial[rules.base]
            amount = f" {_fixed(quantity)}" if quantity is not None else ""
            ownership = (f"\nВ начале сессии ты указал {rules.base}{amount}. "
                         "Если этот остаток ещё есть, покупка увеличит долю актива.")
        reader = self.readers.get(venue)
        if reader is None:
            depth = await market.depth(symbol)
            ask = depth.asks[0][0]
            if not self.is_current(card, time.time()) or not _decimal(plan["entry_min"]) <= ask <= _decimal(plan["entry_max"]):
                return "Текущая цена вышла за условия входа."
            return (f"{symbol} · {venue.upper()} · текущая цена покупки {_fixed(ask)} {rules.quote}. "
                    f"Для расчёта объёма нужен Read.{ownership}")
        positions = self.ledger.open_positions(self.route)
        if len(positions) >= MAX_OPEN_POSITIONS:
            return "Уже веду 16 открытых позиций. Новый объём рассчитаю после освобождения места."
        if active.budget is None:
            return "Сначала укажи бюджет сессии."
        balance, conversion = await asyncio.gather(reader.balance(rules.quote), self._quote_per_usdt(market, rules.quote))
        committed, open_risk, correlated = _ZERO, _ZERO, 0
        for position in positions:
            old = self._card(position.signal)
            if old and old["event_id"] == card["event_id"]:
                correlated += 1
            if position.session != active.id:
                continue
            if position.open_cost is None or old is None:
                return "Есть неоценённые комиссии или позиция. Сначала сверь открытые сделки."
            currency = position.symbol.split("/")[1]
            rate = conversion if currency == rules.quote else await self._quote_per_usdt(market, currency)
            committed += position.open_cost / rate
            old_plan = old["plan"]
            exit_cost = _decimal(old_plan["fee_rate"]) + _decimal(old_plan["extra_cost_per_side"])
            unit_risk = max(position.entry_price - _decimal(old_plan["stop"]) * (_ONE - exit_cost), _ZERO)
            open_risk += position.quantity * unit_risk / rate
        depth = await market.depth(symbol)
        current = self.sessions.active(self.route, as_of=time.time())
        if current is None or current.id != active.id or not self.is_current(card, time.time()):
            return "Пока сверял остаток и стакан, срок входа истёк."
        limit, quantity, average = self._reserve(
            card, active.id, active.budget, rules, depth, balance, conversion, committed, open_risk,
        )
        text = (f"{symbol} · {venue.upper()}\nОбъём сценария {_fixed(quantity)} {rules.base}. "
                f"Предел цены {_fixed(limit)} {rules.quote}. Стакан даёт среднюю {_short(average)}.")
        stop, tp1, tp2 = (_grid(plan[level], rules) for level in ("stop", "tp1", "tp2"))
        text += f"\nПо шагу биржи · стоп {_fixed(stop)} · цели {_fixed(tp1)} и {_fixed(tp2)} {rules.quote}."
        if correlated:
            text += f"\nОткрытых позиций по тому же событию {correlated}."
        return text + ownership

    def _reserve(self, card, session, budget, rules, depth, balance, conversion, committed, open_risk):
        plan = card["plan"]
        with closing(self.ledger.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            db.execute("DELETE FROM signal_size_reservations WHERE route=? AND expires_at<=?", (self.route, now))
            holds = db.execute("""
                SELECT h.quote,h.value_usdt,h.risk_usdt,h.native_value FROM signal_size_reservations h
                LEFT JOIN signal_positions p ON p.route=h.route AND p.signal=h.signal
                WHERE h.route=? AND h.session=? AND h.signal!=? AND p.signal IS NULL
            """, (self.route, session, card["id"])).fetchall()
            committed += sum((Decimal(hold["value_usdt"]) for hold in holds), _ZERO)
            open_risk += sum((Decimal(hold["risk_usdt"]) for hold in holds), _ZERO)
            balance -= sum((Decimal(hold["native_value"]) for hold in holds if hold["quote"] == rules.quote), _ZERO)
            cash = min(balance, (budget - committed) * conversion, budget * _decimal(MAX_POSITION_FRACTION) * conversion)
            risk = (budget * _decimal(RISK_PER_TRADE) - open_risk) * conversion
            price, quantity, average = _modeled_size(rules, depth, plan, spendable=cash, risk=risk)
            fee = _decimal(plan["fee_rate"]) + _decimal(plan["extra_cost_per_side"])
            value = price * (_ONE + fee) * quantity
            loss = value - _grid(plan["stop"], rules) * (_ONE - fee) * quantity
            db.execute("""
                INSERT OR REPLACE INTO signal_size_reservations VALUES(?,?,?,?,?,?,?,?)
            """, (self.route, card["id"], session, rules.quote, str(value / conversion), str(loss / conversion),
                  str(value), str(card["expires_at"])))
            return price, quantity, average

    async def _order_action(self, card: dict, action: str, order: str | None) -> PositionReply:
        side = "buy" if action == "b" else "sell"
        venue, symbol, signal = card["venue"], card["symbol"], card["id"]
        reader = self.readers.get(venue)
        if reader is None:
            return PositionReply(f"Подключи Read для {venue.upper()}, чтобы связать исполнение.")
        position = self.ledger.get(self.route, signal)
        if side == "sell" and (position is None or position.account != reader.account):
            return PositionReply("Сначала привяжи покупку на том же аккаунте.")
        if side == "buy" and position is not None:
            return PositionReply(self._position_line(position))
        start = max(float(card["issued_at"]), float(card["delivered_at"] or card["issued_at"]))
        rows = await reader.read(symbol, start=start, order=order)
        if order is not None:
            fills = [fill for fill in rows if fill.side == side and fill.order == order and fill.stamp >= start]
            placed = self.ledger.bind(self.route, signal, card["session_id"], venue, symbol, reader.account, side, fills)
            late = " · покупка исполнена после срока карточки" if side == "buy" and fills[0].stamp >= card["expires_at"] else ""
            return PositionReply("Исполнение связано. " + self._position_line(placed) + late)
        known = {order_id for order_id, _ in self.ledger.orders(self.route, signal)}
        grouped: dict[str, list[Fill]] = defaultdict(list)
        for fill in rows:
            if fill.side == side and fill.stamp >= start and fill.order not in known:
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

    def report(self, session: Session) -> str:
        return self._statistics(venue=session.venue, session_id=session.id)

    def _statistics(self, *, venue: str | None, session_id: int | None = None) -> str:
        positions = self.ledger.positions(self.route, venue=venue, session=session_id)
        with closing(self.ledger.connect()) as db:
            sent, unlinked = db.execute("""
                SELECT COUNT(*),COALESCE(SUM(s.expires_at<=? AND p.signal IS NULL),0)
                FROM live_setups s JOIN telegram_deliveries d ON d.signal_id=s.id
                LEFT JOIN signal_positions p ON p.signal=s.id AND p.route=d.route
                WHERE d.route=? AND d.state='sent' AND json_extract(s.payload,'$.session_id') IS NOT NULL
                AND (? IS NULL OR s.venue=?) AND (? IS NULL OR json_extract(s.payload,'$.session_id')=?)
            """, (time.time(), self.route, venue, venue, session_id, session_id)).fetchone()
        lines = [f"Привязано входов {len(positions)}/{sent}. Истёкших карточек без связанного входа {unlinked}."]
        lines.extend(self._position_line(position) for position in positions[:8])
        for quote in sorted({position.symbol.split("/")[1] for position in positions}):
            covered = [position for position in positions if position.symbol.endswith("/" + quote)]
            known = [position.realized for position in covered if position.realized is not None]
            if known:
                lines.append(f"PnL связанных исполнений {sum(known, _ZERO):+.8g} {quote}.")
            closed = sorted((position for position in covered if position.closed_at is not None),
                            key=lambda position: position.closed_at or 0)
            cumulative = peak = drawdown = _ZERO
            for position in closed:
                if position.realized is not None:
                    cumulative += position.realized
                    peak = max(peak, cumulative)
                    drawdown = max(drawdown, peak - cumulative)
            if closed:
                lines.append(f"Просадка по закрытым карточкам {_short(drawdown)} {quote}.")
        return "\n".join(lines)

    def _notice(self, signal: str, kind: str) -> bool:
        with closing(self.ledger.connect()) as db, db:
            return bool(db.execute(
                "INSERT OR IGNORE INTO signal_position_notices VALUES(?,?,?)", (self.route, signal, kind),
            ).rowcount)

    async def watch(self, notify: Callable[[str, int], Awaitable[object]]) -> None:
        last_sync = 0.0
        while True:
            opened = self.ledger.open_positions(self.route)
            if opened and time.monotonic() - last_sync >= 30:
                last_sync = time.monotonic()
                for position in opened:
                    reader = self.readers.get(position.venue)
                    card = self._card(position.signal)
                    if reader is None or reader.account != position.account or card is None:
                        continue
                    for order, side in self.ledger.orders(self.route, position.signal):
                        try:
                            async with asyncio.timeout(5):
                                fills = await reader.read(position.symbol, start=float(card["issued_at"]), order=order)
                                status = self.ledger.bind(
                                    self.route, position.signal, position.session, position.venue,
                                    position.symbol, position.account, side, fills,
                                )
                        except (TimeoutError, FillHistoryUnavailable, PositionError):
                            continue
                        if status.closed_at is not None and self._notice(position.signal, "closed"):
                            await notify(self._position_line(status), card["telegram_message_id"])
                opened = self.ledger.open_positions(self.route)
            for venue in {position.venue for position in opened}:
                selected = [position for position in opened if position.venue == venue]
                quotes = await load_fresh_quotes(self.markets[venue], (position.symbol for position in selected))
                for position in selected:
                    card = self._card(position.signal)
                    if card is None or (quote := quotes.get(position.symbol)) is None:
                        continue
                    plan = card["plan"]
                    for kind, label, touched in (
                        ("stop", "цена продажи на уровне стопа", quote.bid <= plan["stop"]),
                        ("tp1", "цена продажи достигла первой цели", quote.bid >= plan["tp1"]),
                        ("tp2", "цена продажи достигла второй цели", quote.bid >= plan["tp2"]),
                    ):
                        if touched and self._notice(position.signal, kind):
                            await notify(
                                f"{position.symbol} · {venue.upper()} · {label}. Остаток {_fixed(position.quantity)}.",
                                card["telegram_message_id"],
                            )
            await asyncio.sleep(5)

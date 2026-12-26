"""Report actual trade outcomes and durable signal-delivery evidence."""

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_DOWN, Decimal, InvalidOperation, localcontext
from sqlite3 import Connection, Row
from statistics import median

from live_account_risk import moscow_day_start
from live_execution_ledger import (
    ExecutionLedger,
    Fill,
    Position,
    PositionValuation,
    execution_sync_is_fresh,
)
from live_execution_quality import execution_detail_lines
from live_session import (
    _MOSCOW_TIME,
    Session,
    SessionJournal,
    moscow_week_start,
)
from live_session_pnl import RealizedFlow, calculate_pnl
from live_telegram import MARKET_CHART_SOURCE
from market import DEFAULT_QUOTE_MAX_AGE, SUPPORTED_EXCHANGES
from weekly_goal import WEEKLY_CONTINUATION_PERCENT, WEEKLY_PROFIT_TARGET

_ZERO = Decimal(0)
_REPORT_GROUPS = 6
_SESSION_WINDOW_SECONDS = 12 * 60 * 60
_WINDOW_MARK_MAX_AGE = 20
_WALLET_SCOPE = ("Доходность всего кошелька здесь не рассчитана. Для неё нужны снимки активов "
                 "и обязательств, история пополнений и выводов.")


def _plain(value: Decimal, *, signed: bool = False, exact: bool = False) -> str:
    text = format(value, ("+" if signed else "") + ("f" if exact else ".8g"))
    return text.rstrip("0").rstrip(".") if "." in text and "e" not in text else text


@dataclass
class _Period:
    exact: list[RealizedFlow] = field(default_factory=list)
    estimated: list[RealizedFlow] = field(default_factory=list)
    covered: int = 0
    missing: int = 0

    def add(self, value: PositionValuation, *, estimate: bool, later_than: float | None = None) -> None:
        if value.realized is None:
            self.missing += 1
            return
        self.covered += 1
        (self.estimated if estimate else self.exact).extend(
            flow for flow in value.flows if later_than is None or flow.stamp > later_than
        )


@dataclass
class _Group:
    period: _Period = field(default_factory=_Period)
    after: _Period = field(default_factory=_Period)
    missing_fees: int = 0
    open_positions: int = 0
    marks: list[Decimal] = field(default_factory=list)
    comparable: list[tuple[Decimal, Decimal]] = field(default_factory=list)


def _foreign_fee(fills: Sequence[Fill], base: str, quote: str) -> bool:
    return any(fill.fee and fill.fee_currency not in (base, quote) for fill in fills)


def _open_quantity(fills: Sequence[Fill], asset: str) -> Decimal:
    return sum(((fill.quantity if fill.side == "buy" else -fill.quantity)
                + (fill.fee if fill.fee_currency == asset else _ZERO) for fill in fills), _ZERO)


def _known_drawdown(flows: Sequence[RealizedFlow]) -> Decimal:
    # Concurrent fills on different instruments have no common within-timestamp sequence.
    by_stamp: dict[float, Decimal] = defaultdict(Decimal)
    for flow in flows:
        by_stamp[flow.stamp] += flow.amount
    balance = peak = drawdown = _ZERO
    for stamp in sorted(by_stamp):
        balance += by_stamp[stamp]
        peak = max(peak, balance)
        drawdown = max(drawdown, peak - balance)
    return drawdown


def _cards(db: Connection, route: str, venue: str | None, session_id: int | None, as_of: float) -> list[Row]:
    return list(db.execute("""
        SELECT s.id,s.venue,s.symbol,s.issued_at,s.expires_at,s.status,d.state,d.sent_at,k.stamp AS skip_at,
               CASE WHEN s.source<>? THEN json_extract(s.payload,'$.published_at') END AS published_at,
               json_extract(s.payload,'$.plan.quote_observed_at') AS quote_at,
               json_extract(s.payload,'$.plan.quote_asset') AS quote_asset,
               CASE WHEN json_type(s.payload,'$.plan.price') IN ('real','integer')
                    THEN json_extract(s.payload,'$.plan.price') END AS card_price
        FROM live_setups s JOIN telegram_deliveries d ON d.signal_id=s.id
        LEFT JOIN signal_owner_skips k ON k.signal=s.id AND k.route=d.route AND k.stamp<=?
        WHERE d.route=? AND s.issued_at<=? AND json_extract(s.payload,'$.session_id') IS NOT NULL
        AND (? IS NULL OR s.venue=?) AND (? IS NULL OR json_extract(s.payload,'$.session_id')=?)
        ORDER BY s.issued_at,s.id
    """, (MARKET_CHART_SOURCE, as_of, route, as_of, venue, venue, session_id, session_id)))


def _entry_costs(
    card: Row, symbol: str, buys: Sequence[Fill], first: float, as_of: float,
) -> tuple[Decimal, Decimal | None] | None:
    base, quote = symbol.split("/")
    sent = card["sent_at"]
    if (card["state"] != "sent" or sent is None or not card["issued_at"] <= sent <= first <= as_of
            or card["symbol"] != symbol or (card["quote_asset"] or "USDT") != quote
            or card["card_price"] is None):
        return None
    reference = Decimal(str(card["card_price"]))
    if not reference.is_finite() or reference <= 0:
        return None
    with localcontext() as ctx:
        ctx.prec = 60
        quantity = sum((fill.quantity for fill in buys), _ZERO)
        paid = sum((fill.quote_amount if fill.quote_amount is not None else fill.quantity * fill.price
                    for fill in buys), _ZERO)
        price_change = (paid / (quantity * reference) - 1) * 100
        if _foreign_fee(buys, base, quote):
            return price_change, None
        net_quantity = quantity + sum((fill.fee for fill in buys if fill.fee_currency == base), _ZERO)
        pnl = calculate_pnl((fill.record(symbol) for fill in buys), start=0, end=as_of)
        cost = pnl.open_cost if quote == "USDT" else next(
            (total.open_cost for total in pnl.other_quotes if total.currency == quote), _ZERO,
        )
        net_change = (cost / (net_quantity * reference) - 1) * 100 if cost > 0 and net_quantity > 0 else None
        return price_change, net_change


def _delivery(
    cards: Sequence[Row], first_buys: Mapping[str, float], entry_costs: Mapping[str, tuple[Decimal, Decimal | None]],
    as_of: float,
) -> list[str]:
    counts: Counter[str] = Counter()
    send_delays, entry_delays = [], []
    news_quote, news_sent, news_buy = [], [], []
    for card in cards:
        published, quote_at = card["published_at"], card["quote_at"]
        valid_publication = isinstance(published, (float, int)) and 0 < published <= card["issued_at"]
        if published is not None and valid_publication and isinstance(quote_at, (float, int)) and (
            published <= quote_at <= card["issued_at"]
        ):
            news_quote.append(quote_at - published)
        sent = card["sent_at"]
        if card["state"] != "sent" or (sent is not None and sent > as_of):
            state = card["state"]
            bucket = {"rejected": "undelivered", "skipped": "undelivered", "unconfirmed": "unknown"}.get(
                state, "queued",
            )
            counts[bucket] += 1
            continue
        counts["sent"] += 1
        trusted_time = sent is not None and card["issued_at"] <= sent <= as_of
        if sent is not None and trusted_time:
            send_delays.append(sent - card["issued_at"])
            if published is not None and valid_publication:
                news_sent.append(sent - published)
        first = first_buys.get(card["id"])
        if first is not None:
            counts["bound"] += 1
            if first >= card["expires_at"]:
                counts["late"] += 1
            if sent is not None and trusted_time and first >= sent:
                entry_delays.append(first - sent)
                if published is not None and valid_publication:
                    news_buy.append(first - published)
        elif card["skip_at"] is not None:
            counts["owner_skip"] += 1
        elif card["status"] == "cancelled":
            counts["cancelled"] += 1
        elif card["expires_at"] <= as_of:
            counts["expired"] += 1
        else:
            counts["valid"] += 1
    lines = [
        f"Карточек {len(cards)} · доставлено {counts['sent']} · привязано {counts['bound']}.",
        (
            f"Пропущено владельцем {counts['owner_skip']} · истекло без связи {counts['expired']} "
            f"· отменено {counts['cancelled']} · ещё действуют {counts['valid']}."
        ),
        (
            f"Не доставлено {counts['undelivered']} · доставка не подтверждена {counts['unknown']} "
            f"· в очереди {counts['queued']}."
        ),
    ]
    if counts["sent"]:
        lines.append(f"Подтверждённые покупки {counts['bound']}/{counts['sent']} доставленных. "
                     f"Доля пропусков владельцем {counts['owner_skip'] / counts['sent']:.1%} "
                     f"({counts['owner_skip']}/{counts['sent']} доставленных).")
    if counts["late"]:
        lines.append(f"Покупок после срока карточки {counts['late']}.")
    if send_delays:
        lines.append(f"Медиана от выпуска до доставки {median(send_delays):.1f} с ({len(send_delays)} карт.).")
    if entry_delays:
        lines.append(f"Медиана от доставки до первой покупки {median(entry_delays):.1f} с ({len(entry_delays)} вх.).")
    if counts["bound"]:
        lines.append(f"Покрытие задержки до покупки {len(entry_delays)}/{counts['bound']}.")
        prices = [price for price, _ in entry_costs.values()]
        costs = [cost for _, cost in entry_costs.values() if cost is not None]
        if prices:
            lines.append(f"Отклонение цены входа от карточки {median(prices):+.2f}% · медиана без комиссии.")
        if costs:
            lines.append(f"Отклонение стоимости с комиссиями {median(costs):+.2f}% · медиана от цены карточки.")
        lines.append(f"Цена {len(prices)}/{counts['bound']} · цена и комиссии {len(costs)}/{counts['bound']} "
                     "привязанных покупок. Учтены известные исполнения.")
    publication_delays = [
        f"{name} {median(samples):.1f} с ({len(samples)})"
        for name, samples in (("до котировки", news_quote), ("до доставки", news_sent), ("до покупки", news_buy))
        if samples
    ]
    if publication_delays:
        lines.append("Медиана от публикации · " + " · ".join(publication_delays) + ".")
    return lines


def _paired_outcome(
    db: Connection, ledger: ExecutionLedger, route: str, position: Position, card: Row,
    fills: Sequence[Fill], value: PositionValuation, cutoff: float,
) -> tuple[Decimal, Decimal] | None:
    realized = value.realized
    if (position.closed_at is None or position.closed_at > cutoff or realized is None or card["state"] != "sent"
            or card["status"] == "cancelled"
            or _foreign_fee(fills, position.symbol.split("/")[0], value.currency)):
        return None
    buys = [fill for fill in fills if fill.side == "buy"]
    if not buys or max(fill.stamp for fill in buys) >= card["expires_at"]:
        return None
    first = min(fill.stamp for fill in buys)
    if card["sent_at"] is None or first < card["sent_at"] or first < card["issued_at"]:
        return None
    linked = ledger.linked_orders(route, position.signal, db=db)
    if not linked or any(not link.reconciled for link in linked):
        return None
    row = db.execute("""
        SELECT payload FROM signal_checked_plans WHERE route=? AND signal=? AND shown_at IS NOT NULL AND shown_at<=?
        ORDER BY shown_at DESC,created_at DESC,version DESC LIMIT 1
    """, (route, position.signal, first)).fetchone()
    if row is None:
        return None
    try:
        payload = json.loads(row["payload"])
        price, quantity, risk, modeled = (Decimal(payload[field]) for field in
                                         ("price", "quantity", "stressed_loss", "stressed_ratio"))
    except (InvalidOperation, KeyError, TypeError, ValueError):
        return None
    if not all(value.is_finite() and value > 0 for value in (price, quantity, risk, modeled)):
        return None
    if sum((fill.quantity for fill in buys), _ZERO) != quantity or any(fill.price > price for fill in buys):
        return None
    return modeled, realized / risk


def _period_lines(period: _Period, label: str, quote: str) -> list[str]:
    lines = []
    if period.exact:
        pnl = sum((flow.amount for flow in period.exact), _ZERO)
        lines.append(f"{label} · реализовано {_plain(pnl, signed=True)} {quote}.")
    if period.estimated:
        pnl = sum((flow.amount for flow in period.estimated), _ZERO)
        lines.append(f"{label} · сделки с оценкой комиссий ≈{_plain(pnl, signed=True)} {quote}.")
    if period.covered and not (period.exact or period.estimated):
        lines.append(f"{label} · по позициям с оценкой продаж пока нет.")
    if period.missing:
        lines.append(f"{label} · полная оценка {period.covered}/{period.covered + period.missing} поз.")
    return lines


def _currency_lines(group: _Group, venue: str, quote: str, *, session_cutoff: bool) -> list[str]:
    label = "До конца сессии" if session_cutoff else "За отчётный период"
    lines = [f"{venue.upper()} · {quote}", *_period_lines(group.period, label, quote)]
    if session_cutoff and (group.after.exact or group.after.estimated or group.after.missing):
        lines.extend(_period_lines(group.after, "После срока сессии", quote))
    if group.period.exact:
        estimate = _plain(_known_drawdown(group.period.exact))
        lines.append(f"Просадка по подтверждённым продажам {estimate} {quote} (учтены потоки с точными комиссиями).")
    if group.missing_fees:
        lines.append(f"Без оценки комиссий {group.missing_fees} исп.")
    if group.marks:
        pnl = sum(group.marks, _ZERO)
        lines.append(f"Оценка открытого PnL {_plain(pnl, signed=True)} {quote} · "
                     f"{len(group.marks)}/{group.open_positions}.")
    elif group.open_positions:
        lines.append(f"Свежие оценки открытых позиций 0/{group.open_positions}.")
    if group.comparable:
        expected, realized = zip(*group.comparable, strict=True)
        average_model = sum(expected, _ZERO) / len(expected)
        average_real = sum(realized, _ZERO) / len(realized)
        lines.append(f"Сопоставимых закрытых карточек {len(expected)} · средний сценарий {average_model:.2f} R "
                     f"· факт {average_real:+.2f} R.")
        winners = sum(value > 0 for value in realized)
        lines.append(f"Из них с чистой прибылью {winners}/{len(realized)}.")
    return lines


def _notice_delays(
    db: Connection, route: str, venue: str | None, session_id: int | None, *, start: float, cutoff: float,
) -> list[str]:
    # Only auto-detected fills and actually sent exits have the required timestamps.
    if "sent_at" not in {row[1] for row in db.execute("PRAGMA table_info(trade_notices)")}:
        return []
    entries, exits = [], []
    rows = db.execute("""
        SELECT json_extract(n.payload, '$.detected_at') AS detected,
               json_extract(n.payload, '$.first_fill_at') AS filled,
               json_extract(n.payload, '$.exit_quote_at') AS quote, n.state, n.sent_at
        FROM trade_notices n JOIN signal_positions p ON p.route=n.route
          AND p.signal=json_extract(n.payload, '$.detected_signal')
        WHERE n.route=? AND (? IS NULL OR p.venue=?) AND (? IS NULL OR p.session=?)
          AND n.identity LIKE 'position:%'
    """, (route, venue, venue, session_id, session_id))
    for row in rows:
        at, filled, quote, sent = row["detected"], row["filled"], row["quote"], row["sent_at"]
        if at is None or not start <= at <= cutoff:
            continue
        if filled is not None and start <= filled <= at:
            entries.append(at - filled)
        if quote is not None and quote <= at and row["state"] == "sent" and sent is not None and at <= sent <= cutoff:
            exits.append(sent - at)
    lines = []
    if entries:
        lines.append(f"Покупка → автообнаружение · медиана {median(entries):.1f} с ({len(entries)}).")
    if exits:
        lines.append(f"Обнаружение уровня → отправка уведомления · медиана {median(exits):.1f} с ({len(exits)}).")
    return lines


def position_statistics(
    ledger: ExecutionLedger, route: str, *, venue: str | None, session: Session | None, as_of: float,
    marks: Mapping[str, tuple[float, Decimal]],
) -> str:
    """Summarize one consistent local snapshot with provenance labels and a hard time cutoff."""
    session_id = session.id if session is not None else None
    session_cutoff = session is not None and session.ends_at is not None and session.ends_at <= as_of
    cutoff = min(as_of, session.ends_at) if session is not None and session.ends_at is not None else as_of
    groups: dict[tuple[str, str], _Group] = defaultdict(_Group)
    first_buys: dict[str, float] = {}
    entry_costs: dict[str, tuple[Decimal, Decimal | None]] = {}
    with closing(ledger.connect()) as db, db:
        db.execute("BEGIN")
        cards = _cards(db, route, venue, session_id, as_of)
        by_signal = {card["id"]: card for card in cards}
        for position in ledger.positions(route, venue=venue, session=session_id, db=db):
            card = by_signal.get(position.signal)
            if card is None:
                continue
            fills = [Fill.from_record(row) for row in ledger.records(route, position.signal, db=db)]
            fills = [fill for fill in fills if fill.stamp <= as_of]
            if not (buys := [fill for fill in fills if fill.side == "buy"]):
                continue
            first = min(fill.stamp for fill in buys)
            first_buys[position.signal] = first
            if (costs := _entry_costs(card, position.symbol, buys, first, as_of)) is not None:
                entry_costs[position.signal] = costs
            asset, quote = position.symbol.split("/")
            group = groups[position.venue, quote]
            current = ledger.valuation(route, position, db=db, end=as_of)
            group.missing_fees += len(current.missing_fees)
            period_fills = [fill for fill in fills if fill.stamp <= cutoff]
            value = ledger.valuation(route, position, db=db, end=cutoff) if session_cutoff else current
            if period_fills:
                group.period.add(value, estimate=_foreign_fee(period_fills, asset, quote))
            if session_cutoff and any(fill.side == "sell" and fill.stamp > cutoff for fill in fills):
                group.after.add(current, estimate=_foreign_fee(fills, asset, quote), later_than=cutoff)
            if pair := _paired_outcome(db, ledger, route, position, card, period_fills, value, cutoff):
                group.comparable.append(pair)
            if _open_quantity(fills, asset) > 0:
                group.open_positions += 1
                if (mark := marks.get(position.signal)) is not None:
                    stamp, amount = mark
                    if (current.open_cost is not None and math.isfinite(stamp) and amount.is_finite()
                            and max(fill.stamp for fill in fills) <= stamp <= as_of
                            and as_of - stamp <= DEFAULT_QUOTE_MAX_AGE):
                        group.marks.append(amount)
        execution = execution_detail_lines(
            ledger, route, db=db, session_id=session_id, as_of=cutoff, venue=venue,
            start=(session.started_at or 0) if session is not None else 0,
        )
        execution.extend(_notice_delays(db, route, venue, session_id, cutoff=cutoff,
                                        start=(session.started_at or 0) if session is not None else 0))
    lines = [*_delivery(cards, first_buys, entry_costs, as_of), *execution]
    for (exchange, quote), group in sorted(groups.items())[:_REPORT_GROUPS]:
        lines.extend(_currency_lines(group, exchange, quote, session_cutoff=session_cutoff))
    if len(groups) > _REPORT_GROUPS:
        lines.append(f"Остальных групп площадка/валюта {len(groups) - _REPORT_GROUPS}.")
    return "\n".join(lines)


def has_unresolved_purchase(db: Connection, route: str, venue: str, account: str) -> bool:
    pending = db.execute("""
        SELECT 1 FROM unlinked_buys b
        WHERE b.route=? AND b.venue=? AND b.account=? AND b.state='pending'
        AND NOT EXISTS (
            SELECT 1 FROM signal_order_links l WHERE l.venue=b.venue AND l.account=b.account
            AND l.symbol=b.symbol AND l.order_id=b.order_id
        ) LIMIT 1
    """, (route, venue, account)).fetchone()
    return pending is not None


def has_unresolved_sale(db: Connection, route: str, venue: str, account: str) -> bool:
    pending = db.execute("""
        SELECT 1 FROM unlinked_sales sale WHERE route=? AND venue=? AND account=? AND state='pending'
        AND NOT EXISTS (
            SELECT 1 FROM signal_order_links link WHERE link.venue=sale.venue AND link.account=sale.account
            AND link.symbol=sale.symbol AND link.order_id=sale.order_id
        ) LIMIT 1
    """, (route, venue, account)).fetchone()
    return pending is not None


def _sync_current(
    db: Connection, route: str, venue: str, account: str, *, as_of: float, latest_sale: float,
) -> bool:
    sync = db.execute("""
        SELECT account,last_success,matched,total FROM execution_sync
        WHERE route=? AND venue=? AND checked_at<=? ORDER BY checked_at DESC LIMIT 1
    """, (route, venue, as_of)).fetchone()
    if (sync is None or sync["account"] != account or not execution_sync_is_fresh(sync["last_success"], as_of=as_of)
            or sync["last_success"] < latest_sale
            or sync["total"] <= 0 or sync["matched"] != sync["total"]):
        return False
    return not (has_unresolved_sale(db, route, venue, account) or has_unresolved_purchase(db, route, venue, account))


@dataclass
class _Sales:
    start: float
    budget: Decimal | None
    account_count: int
    exact: list[RealizedFlow]
    estimated: list[RealizedFlow]
    missing: int
    other_quotes: int
    sold: int
    current: bool
    opened: int
    carried: int

    @property
    def complete(self) -> bool:
        return (self.current and not (self.missing or self.estimated or self.other_quotes or self.opened or self.carried)
                and len(self.exact) == self.sold)

    @property
    def net(self) -> Decimal:
        return sum((flow.amount for flow in self.exact), _ZERO)

    @property
    def verified(self) -> tuple[Decimal, Decimal] | None:
        if self.budget is None or not self.sold or not self.complete:
            return None
        return self.budget, self.net


def _sales(
    ledger: ExecutionLedger, route: str, *, venue: str, as_of: float, weekly: bool, db: Connection | None = None,
) -> _Sales:
    if db is None:
        with closing(ledger.connect()) as connection, connection:
            connection.execute("BEGIN")
            return _sales(ledger, route, venue=venue, as_of=as_of, weekly=weekly, db=connection)
    start = moscow_week_start(as_of) if weekly else moscow_day_start(as_of)
    accounts: set[str] = set()
    exact: list[RealizedFlow] = []
    estimated: list[RealizedFlow] = []
    missing = other_quotes = sold = opened = carried = 0
    latest_sale = start
    orders_complete = True
    budget = SessionJournal.first_budget(db, route, venue, start=start, end=as_of)
    if budget is not None and (not budget.is_finite() or budget <= _ZERO):
        budget = None
    for position in ledger.positions(route, venue=venue, closed_since=start, db=db):
        fills = [Fill.from_record(row) for row in ledger.records(route, position.signal, db=db)]
        fills = [fill for fill in fills if fill.stamp <= as_of]
        sales = [fill.stamp for fill in fills if fill.side == "sell" and fill.stamp >= start]
        base, quote = position.symbol.split("/")
        if weekly:
            # A position may already be closed in storage but still open at the report cutoff.
            is_open = _open_quantity(fills, base) > _ZERO
            from_previous_week = bool(sales) and any(fill.stamp < start for fill in fills)
            opened += is_open
            carried += from_previous_week
            if is_open or from_previous_week:
                # Partial sales and gains on inventory with no Monday valuation cannot certify this week.
                continue
        if not sales:
            continue
        if ledger.linked_orders(route, position.signal, pending_only=True, db=db):
            orders_complete = False
        count = len(sales)
        latest_sale = max(latest_sale, max(sales))
        sold += count
        accounts.add(position.account)
        if quote != "USDT":
            other_quotes += count
            continue
        value = ledger.valuation(route, position, db=db, end=as_of)
        if value.realized is None:
            missing += count
            continue
        bucket = estimated if _foreign_fee(fills, base, quote) else exact
        bucket.extend(flow for flow in value.flows if start <= flow.stamp <= as_of)
    current = orders_complete and len(accounts) == 1 and _sync_current(
        db, route, venue, next(iter(accounts)), as_of=as_of, latest_sale=latest_sale,
    )

    return _Sales(
        start=start, budget=budget, account_count=len(accounts), exact=exact, estimated=estimated,
        missing=missing, other_quotes=other_quotes, sold=sold, current=current, opened=opened, carried=carried,
    )


def verified_daily_profit(
    ledger: ExecutionLedger, route: str, *, venue: str, as_of: float, db: Connection | None = None,
) -> tuple[Decimal, Decimal] | None:
    """Return the first budget and verified net realized USDT profit for a configured Read venue."""
    return _sales(ledger, route, venue=venue, as_of=as_of, weekly=False, db=db).verified


def verified_weekly_profit(
    ledger: ExecutionLedger, route: str, *, venue: str, as_of: float, db: Connection | None = None,
) -> tuple[Decimal, Decimal] | None:
    """Return one weekly starting budget and net USDT profit on fully reconciled, closed trades."""
    return _sales(ledger, route, venue=venue, as_of=as_of, weekly=True, db=db).verified


def daily_target_report(
    ledger: ExecutionLedger, route: str, *, venue: str, as_of: float, read_configured: bool,
) -> str:
    """Describe linked sales today, including sales of earlier inventory."""
    sales = _sales(ledger, route, venue=venue, as_of=as_of, weekly=False)
    date = datetime.fromtimestamp(sales.start, _MOSCOW_TIME).strftime("%d.%m.%Y")
    lines = [f"📊 {venue.upper()} · {date} МСК", "Учтены привязанные продажи за день. " + _WALLET_SCOPE]
    if sales.budget is not None:
        lines.append(f"Дневной бюджет первой сессии {_plain(sales.budget)} USDT.")
    else:
        lines.append("Для расчёта процента нужен бюджет первой подтверждённой сессии за сегодня.")
    lines.extend(_sales_lines(sales, venue, read_configured=read_configured, weekly=False))
    return "\n".join(lines)


def record_depth_mark(
    db: Connection, route: str, position: Position, *, observed_at: float, source_at: float | None,
    proceeds: Decimal,
) -> None:
    """Retain the latest full-size simulated exit independently of the 12h snapshot."""
    if (not math.isfinite(observed_at) or observed_at <= 0 or position.quantity <= 0
            or not proceeds.is_finite() or proceeds <= 0
            or (source_at is not None and (not math.isfinite(source_at) or source_at < observed_at))):
        return
    db.execute("""
        INSERT INTO position_depth_marks VALUES(?,?,?,?,?,?)
        ON CONFLICT(route,signal) DO UPDATE SET observed_at=excluded.observed_at,
            source_at=excluded.source_at, quantity=excluded.quantity, proceeds=excluded.proceeds
        WHERE excluded.observed_at>position_depth_marks.observed_at
    """, (route, position.signal, observed_at, source_at, str(position.quantity), str(proceeds)))


def _weekly_mark_lines(
    db: Connection, ledger: ExecutionLedger, route: str, venue: str, as_of: float, opened: int,
) -> list[str]:
    """Estimate only linked inventory at the report time. Never feed an estimate to the weekly goal."""
    proceeds: list[Decimal] = []
    gains: list[Decimal] = []
    accounts = set()
    exchange_times = 0
    for position in ledger.positions(route, venue=venue, closed_since=as_of, db=db):
        fills = [Fill.from_record(row) for row in ledger.records(route, position.signal, db=db)]
        fills = [fill for fill in fills if fill.stamp <= as_of]
        base, quote = position.symbol.split("/")
        quantity = _open_quantity(fills, base)
        if quantity <= 0 or quote != "USDT":
            continue
        accounts.add(position.account)
        latest = max(fill.stamp for fill in fills)
        row = db.execute("""
            SELECT quantity,proceeds,source_at FROM position_depth_marks
            WHERE route=? AND signal=? AND observed_at BETWEEN ? AND ?
            AND (source_at IS NULL OR source_at<=?)
        """, (route, position.signal, max(latest, as_of - DEFAULT_QUOTE_MAX_AGE), as_of, as_of)).fetchone()
        if row is None or Decimal(row["quantity"]) != quantity:
            continue
        value = Decimal(row["proceeds"])
        if not value.is_finite() or value <= 0:
            continue
        proceeds.append(value)
        exchange_times += row["source_at"] is not None
        cost = ledger.valuation(route, position, db=db, end=as_of).open_cost
        if cost is not None:
            gains.append(value - cost)
    lines = [(f"Свежая глубина на весь остаток {len(proceeds)}/{opened}. "
              f"С меткой биржи {exchange_times}, только с временем запроса {len(proceeds) - exchange_times}.")]
    if len(proceeds) != opened or len(accounts) != 1:
        lines.append("Стоимость открытых позиций и открытый PnL неизвестны. Полной оценки одного счёта нет.")
        return lines
    lines.append(f"Оценка продажи открытых остатков после комиссии ≈{_plain(sum(proceeds, _ZERO))} USDT.")
    if len(gains) == opened:
        lines.append(f"Открытый PnL от цены покупки ≈{_plain(sum(gains, _ZERO), signed=True)} USDT.")
    else:
        lines.append("Открытый PnL неизвестен из-за неполной себестоимости.")
    lines.append("Эта оценка не входит в подтверждённый итог недели.")
    return lines


def weekly_target_report(
    ledger: ExecutionLedger, route: str, *, venue: str, as_of: float, read_configured: bool,
) -> str:
    """Report closed linked trades since Moscow Monday, with no wallet-wide return claim."""
    with closing(ledger.connect()) as db, db:
        db.execute("BEGIN")
        sales = _sales(ledger, route, venue=venue, as_of=as_of, weekly=True, db=db)
        reached = SessionJournal.weekly_target_level(db, route, venue, week_start=sales.start)
        marks = _weekly_mark_lines(db, ledger, route, venue, as_of, sales.opened) if sales.opened else []
    date = datetime.fromtimestamp(sales.start, _MOSCOW_TIME).strftime("%d.%m.%Y")
    lines = [
        f"📊 {venue.upper()} · Неделя с {date} 00:00 МСК",
        "Итог по закрытым привязанным сделкам в USDT. " + _WALLET_SCOPE,
        "Для подтверждения цели учитываю только точный результат после комиссий.",
    ]
    target = f"Недельная цель +{WEEKLY_CONTINUATION_PERCENT}%"
    if sales.budget is not None:
        lines.append(f"Бюджет первой сессии недели {_plain(sales.budget, exact=True)} USDT.")
        lines.append(f"{target} = {_plain(sales.budget * WEEKLY_PROFIT_TARGET, exact=True)} USDT.")
    else:
        lines.append(f"{target}. Нужен бюджет первой подтверждённой сессии недели.")
    lines.append(f"Открытых позиций {sales.opened}.")
    lines.extend(marks)
    if sales.carried:
        lines.append(f"Продажи по позициям с прошлых недель исключены. Таких позиций {sales.carried}.")
    lines.extend(_sales_lines(sales, venue, read_configured=read_configured, weekly=True))
    verified = sales.verified if read_configured else None
    if verified is not None:
        budget, net = verified
        gap = budget * WEEKLY_PROFIT_TARGET - net
        if gap <= 0:
            lines.append(f"{target} достигнута.")
        else:
            if reached >= WEEKLY_CONTINUATION_PERCENT:
                lines.append(f"{target} была достигнута ранее.")
            lines.append(f"До цели осталось {_plain(gap, exact=True)} USDT.")
    elif sales.carried:
        lines.append("Из-за переноса позиций нельзя подтвердить результат за эту неделю.")
    elif sales.opened:
        lines.append("Для подтверждения цели нужно закрыть все привязанные позиции и сверить исполнения.")
    return "\n".join(lines)


def _sales_lines(sales: _Sales, venue: str, *, read_configured: bool, weekly: bool) -> list[str]:
    lines = []
    if not read_configured:
        if venue in SUPPORTED_EXCHANGES:
            lines.append("Подключи Read выбранной биржи для проверки исполнений.")
        else:
            lines.append("На этой бирже доступны публичные данные. Сверка исполнений недоступна.")
    if not sales.sold:
        lines.append("Закрытых сделок в расчёте за неделю пока нет." if weekly
                     else "Привязанных продаж за сегодня пока нет.")
        return lines
    if sales.account_count != 1:
        lines.append("Продажи относятся к разным аккаунтам. Нужен отдельный итог по каждому.")
        return lines
    complete = read_configured and sales.complete
    if sales.exact:
        net = sales.net
        label = "привязанных" if complete else "известных"
        amount = _plain(net, signed=True, exact=weekly)
        lines.append(f"Чистый итог {label} продаж {amount} USDT · {len(sales.exact)} из {sales.sold} исп.")
        if complete and sales.budget is not None:
            percent = (net / sales.budget * 100).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
            basis = "бюджета первой сессии недели" if weekly else "дневного бюджета"
            lines.append(f"{percent:+.2f}% от {basis}.")
    if sales.estimated:
        lines.append(f"Продажи с оценкой комиссии ≈{_plain(sum((f.amount for f in sales.estimated), _ZERO), signed=True)} USDT.")
    if sales.missing:
        lines.append(f"Без оценки комиссий или себестоимости {sales.missing} исп.")
    if sales.other_quotes:
        lines.append(f"В других валютах котировки {sales.other_quotes} исп.")
    if not sales.current:
        lines.append("Сверка исполнений неполная или устарела.")
    return lines


def record_session_window_mark(
    db: Connection, route: str, position: Position, *, observed_at: float, proceeds: Decimal,
    source_at: float | None = None,
) -> None:
    """Save the closest executable mark before the session's 12-hour reporting boundary."""
    if (not math.isfinite(observed_at) or observed_at <= 0 or position.quantity <= 0
            or not proceeds.is_finite() or proceeds <= 0
            or (source_at is not None and (not math.isfinite(source_at) or source_at < observed_at))):
        return
    db.execute("""
        INSERT INTO session_window_marks(route,signal,observed_at,quantity,proceeds,source_at)
        SELECT ?,?,?,?,?,? FROM live_sessions AS s
        WHERE s.route=? AND s.id=? AND s.started_at<=? AND
            MIN(s.started_at+?,s.ends_at) BETWEEN ? AND ?
        ON CONFLICT(route,signal) DO UPDATE SET
            observed_at=excluded.observed_at, quantity=excluded.quantity, proceeds=excluded.proceeds,
            source_at=excluded.source_at
        WHERE excluded.observed_at > session_window_marks.observed_at
    """, (route, position.signal, observed_at, str(position.quantity), str(proceeds), source_at,
          route, position.session, observed_at, _SESSION_WINDOW_SECONDS, source_at or observed_at,
          observed_at + _WINDOW_MARK_MAX_AGE))


def session_window_report(
    ledger: ExecutionLedger, route: str, *, session: Session, as_of: float,
    marks: Mapping[str, tuple[float, Decimal]], read_configured: bool,
) -> str:
    """Summarize linked trades in the first 12 hours from the confirmed session's start."""
    start, end, venue, budget = session.started_at, session.ends_at, session.venue, session.budget
    if start is None or end is None or venue is None or budget is None or not budget.is_finite() or budget <= 0:
        return "Запусти сессию через /start. Отчёт появится после её начала."
    deadline = start + _SESSION_WINDOW_SECONDS
    cutoff = min(as_of, end, deadline)
    if cutoff < start:
        return "Окно сессии ещё не началось."
    date_format = "%d.%m %H:%M"
    start_text = datetime.fromtimestamp(start, _MOSCOW_TIME).strftime(date_format)
    cutoff_text = datetime.fromtimestamp(cutoff, _MOSCOW_TIME).strftime(date_format)
    duration_minutes = int((cutoff - start) // 60)
    lines = [
        f"📊 12 часов · {venue.upper()} · сессия №{session.id}",
        f"{start_text} — {cutoff_text} МСК · {duration_minutes // 60} ч {duration_minutes % 60:02d} мин.",
        f"Бюджет на старте {_plain(budget)} USDT.",
        "Учтены привязанные сделки сессии. " + _WALLET_SCOPE,
    ]
    if cutoff < deadline:
        lines.append("Сессия завершена раньше 12 часов." if cutoff == end else "Окно ещё продолжается.")
    if not read_configured:
        lines.append("Подключи Read выбранной биржи для сверки исполнений.")

    flows: list[RealizedFlow] = []
    estimated: list[RealizedFlow] = []
    mark_values: list[Decimal] = []
    exchange_times = 0
    sold = unsupported = carried = opened = unattributed = 0
    accounts: set[str] = set()
    last_sale = start
    orders_complete = True
    with closing(ledger.connect()) as db, db:
        db.execute("BEGIN")
        for position in ledger.positions(route, venue=venue, closed_since=start, db=db):
            fills = [Fill.from_record(row) for row in ledger.records(route, position.signal, db=db)]
            fills = [fill for fill in fills if fill.stamp <= cutoff]
            if not fills:
                continue
            asset, quote = position.symbol.split("/")
            if position.session != session.id:
                if _open_quantity([fill for fill in fills if fill.stamp < start], asset) > 0:
                    carried += 1
                continue
            first_buy = min((fill.stamp for fill in fills if fill.side == "buy"), default=None)
            if first_buy is None or first_buy < start:
                unattributed += 1
                continue
            accounts.add(position.account)
            sales = [fill.stamp for fill in fills if fill.side == "sell"]
            sold += len(sales)
            if sales:
                last_sale = max(last_sale, max(sales))
            if any(not link.reconciled for link in ledger.linked_orders(route, position.signal, db=db)):
                orders_complete = False
            quantity = _open_quantity(fills, asset)
            opened += quantity > 0
            if quote != "USDT":
                unsupported += len(sales)
                continue
            value = ledger.valuation(route, position, db=db, end=cutoff)
            if value.realized is not None:
                bucket = estimated if _foreign_fee(fills, asset, quote) else flows
                bucket.extend(value.flows)
            if quantity <= 0 or value.open_cost is None:
                continue
            last_fill = max(fill.stamp for fill in fills)
            ongoing = cutoff == as_of and cutoff < deadline and cutoff < end
            if ongoing:
                snapshot = db.execute("""
                    SELECT quantity,proceeds,source_at FROM position_depth_marks WHERE route=? AND signal=?
                    AND observed_at BETWEEN ? AND ? AND (source_at IS NULL OR source_at<=?)
                """, (route, position.signal, max(last_fill, cutoff - DEFAULT_QUOTE_MAX_AGE), cutoff, cutoff)).fetchone()
            else:
                snapshot = db.execute("""
                    SELECT quantity,proceeds,source_at FROM session_window_marks WHERE route=? AND signal=?
                    AND observed_at BETWEEN ? AND ? AND (source_at IS NULL OR source_at<=?)
                """, (route, position.signal, max(last_fill, cutoff - _WINDOW_MARK_MAX_AGE), cutoff, cutoff)).fetchone()
            if snapshot is not None and Decimal(snapshot["quantity"]) == quantity:
                proceeds = Decimal(snapshot["proceeds"])
                if proceeds.is_finite() and proceeds > 0:
                    mark_values.append(proceeds - value.open_cost)
                    exchange_times += snapshot["source_at"] is not None
            elif ongoing and (mark := marks.get(position.signal)):
                observed_at, amount = mark
                if max(last_fill, cutoff - DEFAULT_QUOTE_MAX_AGE) <= observed_at <= cutoff and amount.is_finite():
                    mark_values.append(amount)
        required_sync = cutoff if cutoff < as_of or cutoff == deadline or cutoff == end else last_sale
        current = read_configured and len(accounts) == 1 and _sync_current(
            db, route, venue, next(iter(accounts)), as_of=as_of, latest_sale=required_sync,
        )
        execution = execution_detail_lines(
            ledger, route, db=db, session_id=session.id, as_of=cutoff, venue=venue, start=start,
        )
        execution.extend(_notice_delays(db, route, venue, session.id, start=start, cutoff=cutoff))

    if carried:
        lines.append(f"Переходящие позиции прежних сессий {carried} · отдельный учёт.")
    if unattributed:
        lines.append(f"Позиций с неподтверждённой границей входа {unattributed}.")
    if len(accounts) > 1:
        lines.append("Исполнения относятся к разным аккаунтам. Общий процент не рассчитан.")
        return "\n".join(lines)
    complete = current and orders_complete and not unattributed and sold == len(flows)
    if not sold:
        lines.append("Привязанных продаж в окне пока нет.")
    if flows:
        net = sum((flow.amount for flow in flows), _ZERO)
        scope = "привязанных" if complete else "известных"
        lines.append(f"Чистый PnL {scope} продаж {_plain(net, signed=True)} USDT · {len(flows)} из {sold} исп.")
        if complete:
            percent = (net / budget * 100).quantize(Decimal("0.01"), rounding=ROUND_DOWN)
            lines.append(f"{percent:+.2f}% от бюджета на старте.")
    if estimated:
        estimate = sum((flow.amount for flow in estimated), _ZERO)
        lines.append(f"PnL продаж с оценкой комиссий ≈{_plain(estimate, signed=True)} USDT.")
    if unsupported:
        lines.append(f"Продаж в другой валюте котировки {unsupported}.")
    if not complete and (sold or unattributed or accounts):
        lines.append("Полный итог ждёт сверки исполнений, комиссий и валюты котировки.")
    if opened:
        if mark_values:
            marked = sum(mark_values, _ZERO)
            lines.append(f"Оценка открытого PnL {_plain(marked, signed=True)} USDT · {len(mark_values)}/{opened} поз.")
            lines.append(f"С меткой биржи {exchange_times}, без метки биржи {len(mark_values) - exchange_times}.")
        else:
            lines.append(f"Свежих оценок открытых позиций на границе окна 0/{opened}.")
        if len(mark_values) != opened:
            lines.append("Общий открытый PnL неизвестен. Нет полной оценки по глубине стакана.")
    return "\n".join((*lines, *execution))

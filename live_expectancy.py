"""Estimate net execution return for a comparable live technical signal."""

import json
import math
import statistics
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
from decimal import Decimal
from sqlite3 import Row

from live_account_risk import moscow_day_start
from live_execution_ledger import ExecutionLedger, Fill
from live_session_pnl import FillHistoryUnavailable, calculate_pnl
from news_quant import (
    DAY_SECONDS,
    LOOKBACK_DAYS,
    MIN_EVENT_DAYS,
    MIN_EVENTS,
    STANDARD_ERROR_MULTIPLIER,
)
from strategies import BASELINE

CohortKey = tuple[str, str, str]
_ZERO = Decimal(0)


@dataclass(frozen=True)
class ExecutionExpectancy:
    executions: int = 0
    event_count: int = 0
    day_count: int = 0
    mean_net_pct: float | None = None
    lower_net_pct: float | None = None
    status: str = "unknown"
    sales_at_tp1: int = 0
    sales_at_tp2: int = 0
    sales_at_stop: int = 0

    def public(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _Outcome:
    event: str
    event_day: float
    cost: Decimal
    net: Decimal
    sold_at_tp1: bool
    sold_at_tp2: bool
    sold_at_stop: bool


def _outcome(
    row: Row, records: list[dict], cutoff: float,
) -> tuple[CohortKey, _Outcome] | None:
    fills = [Fill.from_record(record) for record in records]
    buys = [fill for fill in fills if fill.side == "buy"]
    sales = [fill for fill in fills if fill.side == "sell"]
    base, quote = row["symbol"].split("/")
    # An unpriced or converted third-currency fee is not an exact execution sample.
    if not buys or not sales or any(fill.fee and fill.fee_currency not in (base, quote) for fill in fills):
        return None
    opened_at = min(fill.stamp for fill in buys)
    closed_at = max(fill.stamp for fill in sales)
    if not row["issued_at"] <= row["sent_at"] <= opened_at < closed_at == row["closed_at"] < cutoff:
        return None
    if any(fill.stamp >= cutoff for fill in fills):
        return None

    pnl = calculate_pnl(records, start=0, end=cutoff)
    spent = calculate_pnl((fill.record(row["symbol"]) for fill in buys), start=0, end=cutoff)
    if pnl.excluded or spent.excluded:
        return None
    if quote != "USDT":
        pnl = next((quote_pnl for quote_pnl in pnl.other_quotes if quote_pnl.currency == quote), None)
        spent = next((quote_pnl for quote_pnl in spent.other_quotes if quote_pnl.currency == quote), None)
    if pnl is None or spent is None or pnl.open_cost != _ZERO or spent.open_cost <= _ZERO:
        return None

    payload = json.loads(row["payload"])
    plan = payload["plan"]
    strategy = plan.get("strategy", BASELINE)
    if not isinstance(strategy, str) or not strategy:
        return None
    stop, tp1, tp2 = (Decimal(str(plan[field])) for field in ("stop", "tp1", "tp2"))
    if not all(level.is_finite() for level in (stop, tp1, tp2)) or not 0 < stop < tp1 <= tp2:
        return None
    return (row["symbol"], row["source"], strategy), _Outcome(
        event=row["event_id"],
        event_day=moscow_day_start(row["issued_at"]),
        cost=spent.open_cost,
        net=pnl.realized,
        sold_at_tp1=any(fill.price >= tp1 for fill in sales),
        sold_at_tp2=any(fill.price >= tp2 for fill in sales),
        sold_at_stop=any(fill.price <= stop for fill in sales),
    )


def _estimate(outcomes: list[_Outcome]) -> ExecutionExpectancy:
    events: dict[str, list[_Outcome]] = defaultdict(list)
    for result in outcomes:
        events[result.event].append(result)
    days: dict[float, list[float]] = defaultdict(list)
    for group in events.values():
        day = min(result.event_day for result in group)
        days[day].append(float(sum(result.net for result in group) * 100 / sum(result.cost for result in group)))
    daily_net = [statistics.fmean(returns) for returns in days.values()]
    mean = statistics.fmean(daily_net)
    lower = None
    status = "unknown"
    if len(events) >= MIN_EVENTS and len(days) >= MIN_EVENT_DAYS:
        lower = mean - STANDARD_ERROR_MULTIPLIER * statistics.stdev(daily_net) / math.sqrt(len(daily_net))
        status = "supported" if lower > 0 else "weak"
    return ExecutionExpectancy(
        executions=len(outcomes),
        event_count=len(events),
        day_count=len(days),
        mean_net_pct=mean,
        lower_net_pct=lower,
        status=status,
        sales_at_tp1=sum(result.sold_at_tp1 for result in outcomes),
        sales_at_tp2=sum(result.sold_at_tp2 for result in outcomes),
        sales_at_stop=sum(result.sold_at_stop for result in outcomes),
    )


def read_live_expectancy(
    ledger: ExecutionLedger, route: str, *, venue: str, as_of: float,
) -> dict[CohortKey, ExecutionExpectancy]:
    """Summarize exactly reconciled executions visible when the next card is considered.

    All results describe selected and executed cards on one venue, symbol, source
    and strategy. Days get equal weight and cluster repeated conditions. The
    lower screening statistic is descriptive and is unavailable for small samples.
    """
    if not math.isfinite(as_of) or as_of <= 0:
        return {}
    samples: dict[CohortKey, list[_Outcome]] = defaultdict(list)
    with closing(ledger.connect()) as db, db:
        db.execute("BEGIN")
        rows = db.execute("""
            SELECT p.signal,p.symbol,p.closed_at,s.source,s.event_id,s.issued_at,s.payload,d.sent_at
            FROM signal_positions AS p
            JOIN live_setups AS s ON s.id=p.signal AND s.venue=p.venue AND s.symbol=p.symbol
            JOIN telegram_deliveries AS d ON d.signal_id=p.signal AND d.route=p.route
            WHERE p.route=? AND p.venue=? AND s.issued_at>=? AND p.closed_at<?
            AND d.state='sent' AND d.sent_at IS NOT NULL
            AND NOT EXISTS (
                SELECT 1 FROM signal_order_links AS o WHERE o.route=p.route AND o.signal=p.signal
                AND (o.reconciled!=1 OR o.order_observed_at IS NULL OR o.order_observed_at>=?
                     OR o.latest_fill_at IS NULL OR o.latest_fill_at>o.order_observed_at)
            )
        """, (route, venue, max(0, as_of - LOOKBACK_DAYS * DAY_SECONDS), as_of, as_of))
        for row in rows:
            try:
                accepted = _outcome(row, ledger.records(route, row["signal"], db=db), as_of)
            except (ArithmeticError, FillHistoryUnavailable, KeyError, TypeError, ValueError):
                continue
            if accepted is not None:
                cohort, outcome = accepted
                samples[cohort].append(outcome)
    return {cohort: _estimate(outcomes) for cohort, outcomes in samples.items()}

"""Measure manual execution from confirmed delivery and linked exchange fills."""

import math
from collections import defaultdict
from decimal import Decimal
from sqlite3 import Connection
from statistics import median

from live_execution_ledger import ExecutionLedger, Fill


def _p90(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.9 * len(ordered)) - 1]


def execution_detail_lines(
    ledger: ExecutionLedger, route: str, *, db: Connection, session_id: int | None,
    as_of: float, venue: str | None = None, start: float = 0,
) -> list[str]:
    """Describe observed delays and price deviation. Temporal matching gives no attribution."""
    rows = db.execute("""
        SELECT p.signal, d.sent_at, d.state
        FROM signal_positions p JOIN telegram_deliveries d ON d.signal_id=p.signal AND d.route=p.route
        WHERE p.route=? AND (? IS NULL OR p.session=?) AND (? IS NULL OR p.venue=?)
    """, (route, session_id, session_id, venue, venue))
    cards = {row["signal"]: (row["sent_at"], row["state"]) for row in rows}
    if not cards:
        return []
    alerts = defaultdict(list)
    columns = {row[1] for row in db.execute("PRAGMA table_info(trade_notices)")}
    if "sent_at" in columns:
        for row in db.execute("""
            SELECT sent_at, json_extract(payload,'$.exit_signal') AS signal,
                   json_extract(payload,'$.exit_reference_bid') AS bid
            FROM trade_notices WHERE route=? AND state='sent' AND sent_at BETWEEN ? AND ?
            AND json_type(payload,'$.exit_signal')='text' ORDER BY sent_at
        """, (route, start, as_of)):
            if row["signal"] in cards and isinstance(row["bid"], str):
                bid = Decimal(row["bid"])
                if bid.is_finite() and bid > 0:
                    alerts[row["signal"]].append((row["sent_at"], bid))

    entry_delays = []
    exit_delays = []
    exit_prices = []
    for signal, (sent, state) in cards.items():
        fills = [Fill.from_record(row) for row in ledger.records(route, signal, db=db)]
        first_buy = min((fill.stamp for fill in fills if fill.side == "buy" and start <= fill.stamp <= as_of),
                        default=None)
        if state == "sent" and first_buy is not None and sent is not None and start <= sent <= first_buy:
            entry_delays.append(first_buy - sent)
        sales = sorted((fill for fill in fills if fill.side == "sell" and start <= fill.stamp <= as_of),
                       key=lambda fill: fill.stamp)
        notices = alerts.get(signal, ())
        for index, (notice_at, bid) in enumerate(notices):
            next_notice = notices[index + 1][0] if index + 1 < len(notices) else math.inf
            first_sale = next((fill for fill in sales if notice_at <= fill.stamp < next_notice), None)
            if first_sale is not None:
                exit_delays.append(first_sale.stamp - notice_at)
                exit_prices.append((first_sale.price / bid - 1) * 100)

    lines = []
    if entry_delays:
        lines.append(f"Задержка до покупки p90 {_p90(entry_delays):.1f} с ({len(entry_delays)} вх.).")
    if exit_delays:
        lines.append(f"Первая продажа после уведомления · медиана {median(exit_delays):.1f} с · "
                     f"p90 {_p90(exit_delays):.1f} с ({len(exit_delays)} пар «уведомление — продажа»).")
        lines.append(f"Первая цена продажи к bid из уведомления {median(exit_prices):+.2f}% · медиана без комиссии.")
    return lines

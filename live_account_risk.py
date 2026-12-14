"""Persist an account's daily loss allowance and exact checked market levels."""

import json
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from sqlite3 import Connection

from live_checked_plan import CheckedPlan
from market import MarketError
from strategies import MAX_POSITION_FRACTION, RISK_PER_TRADE

_MOSCOW = timezone(timedelta(hours=3))
_RISK_FRACTION = Decimal(str(RISK_PER_TRADE))
_CAPITAL_FRACTION = Decimal(str(MAX_POSITION_FRACTION))
_ZERO = Decimal(0)


@dataclass(frozen=True)
class AccountScope:
    route: str
    venue: str
    account: str


@dataclass(frozen=True)
class RiskUsage:
    committed_usdt: Decimal = _ZERO
    open_risk_usdt: Decimal = _ZERO
    pending_risk_usdt: Decimal = _ZERO
    realized_losses_usdt: Decimal = _ZERO
    committed_by_base: tuple[tuple[str, Decimal], ...] = ()


def common_shock(used: RiskUsage, base: str, proposed_cost: Decimal) -> tuple[Decimal, Decimal, list[tuple[str, Decimal]]]:
    """Estimate a 5% simultaneous move down using committed buy costs, including the new plan."""
    exposure = dict(used.committed_by_base)
    exposure[base] = exposure.get(base, _ZERO) + proposed_cost
    total_cost = used.committed_usdt + proposed_cost
    biggest = sorted(exposure.items(), key=lambda row: (-row[1], row[0]))[:3]
    return total_cost, total_cost * Decimal("0.05"), biggest


def moscow_day_start(stamp: float) -> float:
    return datetime.fromtimestamp(stamp, _MOSCOW).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def envelope(
    budget: Decimal, free_quote: Decimal, reserved_quote: Decimal, quote_per_usdt: Decimal,
    daily_limit: Decimal, used: RiskUsage,
) -> tuple[Decimal, Decimal]:
    available = min(
        free_quote - reserved_quote,
        (budget - used.committed_usdt) * quote_per_usdt,
        budget * _CAPITAL_FRACTION * quote_per_usdt,
    )
    remaining = daily_limit - used.open_risk_usdt - used.pending_risk_usdt - used.realized_losses_usdt
    risk = min(budget * _RISK_FRACTION, remaining) * quote_per_usdt
    if min(available, risk) <= 0:
        raise MarketError("Недостаточно средств или исчерпан дневной запас риска.")
    return available, risk


class AccountRiskBook:
    def __init__(self, connect: Callable[[], Connection]):
        self.connect = connect
        with closing(connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS account_risk_limits (
                    route TEXT NOT NULL, venue TEXT NOT NULL, account TEXT NOT NULL, day REAL NOT NULL,
                    max_loss TEXT NOT NULL, PRIMARY KEY(route,venue,account,day)
                );
                CREATE TABLE IF NOT EXISTS signal_checked_plans (
                    route TEXT NOT NULL, signal TEXT NOT NULL, version TEXT NOT NULL,
                    payload TEXT NOT NULL, created_at REAL NOT NULL, shown_at REAL,
                    PRIMARY KEY(route,signal,version)
                );
            """)

    def daily_limit(self, db: Connection, scope: AccountScope, stamp: float, budget: Decimal) -> Decimal:
        identity = (scope.route, scope.venue, scope.account, moscow_day_start(stamp))
        db.execute("INSERT OR IGNORE INTO account_risk_limits VALUES(?,?,?,?,?)",
                   (*identity, str(budget * _RISK_FRACTION)))
        value = db.execute("""
            SELECT max_loss FROM account_risk_limits WHERE route=? AND venue=? AND account=? AND day=?
        """, identity).fetchone()
        return Decimal(value[0])

    def save_plan(self, db: Connection, route: str, signal: str, plan: CheckedPlan, now: float) -> str:
        payload = json.dumps({
            field: str(getattr(plan, field)) for field in ("price", "quantity", "stop", "tp1", "tp2", "fee_rate",
                                                            "tp1_quantity", "tp2_quantity", "stressed_ratio",
                                                            "stressed_loss")
        }, sort_keys=True, separators=(",", ":"))
        version = sha256(payload.encode()).hexdigest()[:20]
        db.execute("INSERT OR IGNORE INTO signal_checked_plans VALUES(?,?,?,?,?,NULL)",
                   (route, signal, version, payload, now))
        return version

    def mark_shown(self, route: str, signal: str, version: str, now: float) -> None:
        with closing(self.connect()) as db, db:
            db.execute("""
                UPDATE signal_checked_plans SET shown_at=? WHERE route=? AND signal=? AND version=?
            """, (now, route, signal, version))

    def shown_levels(self, db: Connection, route: str, signal: str) -> dict[str, Decimal] | None:
        row = db.execute("""
            SELECT payload FROM signal_checked_plans
            WHERE route=? AND signal=? AND shown_at IS NOT NULL ORDER BY shown_at DESC LIMIT 1
        """, (route, signal)).fetchone()
        return {name: Decimal(value) for name, value in json.loads(row[0]).items()} if row else None

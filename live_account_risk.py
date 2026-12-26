"""Persist an account's daily loss allowance and exact checked market levels."""

import json
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, replace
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
_COMMON_DECLINE = Decimal("0.05")
_ZERO = Decimal(0)


@dataclass(frozen=True)
class AccountScope:
    route: str
    venue: str
    account: str


@dataclass(frozen=True)
class WalletCoverage:
    """Counts refer to non-USDT assets in the trading wallet. No account identifiers."""
    assets: int = 0
    unpriced: int = 0
    funding_asset: str = ""
    funding_usdt: Decimal = _ZERO

    def describe(self) -> str:
        if not self.assets:
            return "В торговом кошельке нет остатков других активов помимо USDT."
        text = (f"Из активов торгового кошелька без USDT учтено {self.assets - self.unpriced}/{self.assets}, "
                f"без оценки {self.unpriced}.")
        if self.unpriced:
            text += " Расчёт только по проверенной части. Общий риск счёта неизвестен."
        return text


@dataclass(frozen=True)
class RiskUsage:
    committed_usdt: Decimal = _ZERO
    open_risk_usdt: Decimal = _ZERO
    pending_risk_usdt: Decimal = _ZERO
    realized_losses_usdt: Decimal = _ZERO
    committed_by_base: tuple[tuple[str, Decimal], ...] = ()
    committed_for_event: Decimal = _ZERO
    unlinked_base_cost: Decimal = _ZERO
    committed_by_quote: tuple[tuple[str, Decimal], ...] = ()
    wallet: WalletCoverage = WalletCoverage()
    daily_left_usdt: Decimal | None = None

    def with_wallet_base(
        self, base: str, *, held: Decimal, linked: Decimal, ask_usdt: Decimal,
    ) -> "RiskUsage":
        """Add only units outside the ledger. Pending buys and reserves are not wallet units."""
        if (any(not value.is_finite() or value < 0 for value in (held, linked, ask_usdt))
                or ask_usdt == 0 or held < linked):
            raise MarketError(f"Остаток {base} не согласуется с привязанными позициями. Нужна сверка.")
        cost = (held - linked) * ask_usdt
        if not cost:
            return self
        return replace(self, committed_usdt=self.committed_usdt + cost, unlinked_base_cost=cost,
                       committed_by_base=(*self.committed_by_base, (base, cost)))

    def with_trading_wallet(
        self, *, base: str, quote: str, holdings: Mapping[str, Decimal],
        linked: Mapping[str, Decimal], ask_usdt: Mapping[str, Decimal],
    ) -> "RiskUsage":
        """Price excess wallet units once. Outstanding purchases already consume their funding."""
        reserved = dict(self.committed_by_quote)
        used = self
        unpriced = assets = 0
        funding = _ZERO
        other_costs = []
        for asset in sorted((holdings.keys() | linked.keys()) - {"USDT"}):
            held, tracked = holdings.get(asset, _ZERO), linked.get(asset, _ZERO)
            allocated = reserved.get(asset, _ZERO)
            if (any(not x.is_finite() or x < 0 for x in (held, tracked, allocated)) or held < tracked):
                raise MarketError("Остатки торгового кошелька расходятся с привязанными позициями. Нужна сверка.")
            if not held:
                continue
            assets += 1
            excess = max(_ZERO, held - tracked - allocated)
            if not excess:
                continue
            price = ask_usdt.get(asset)
            if price is None or not price.is_finite() or price <= 0:
                if asset == base:
                    raise MarketError("Не подтверждена цена проверяемого актива.")
                unpriced += 1
                continue
            if asset == base:
                used = used.with_wallet_base(base, held=excess, linked=_ZERO, ask_usdt=price)
            else:
                cost = excess * price
                other_costs.append((asset, cost))
                if asset == quote:
                    funding = cost
        return replace(used,
                       committed_usdt=used.committed_usdt + sum((cost for _, cost in other_costs), _ZERO),
                       committed_by_base=(*used.committed_by_base, *other_costs),
                       wallet=WalletCoverage(assets, unpriced, quote, funding))


def common_shock(used: RiskUsage, base: str, proposed_cost: Decimal) -> tuple[Decimal, Decimal, list[tuple[str, Decimal]]]:
    """Estimate a 5% simultaneous move on tracked costs, wallet remainder and the proposed buy."""
    exposure: dict[str, Decimal] = {}
    for asset, committed in (*used.committed_by_base, (base, proposed_cost)):
        exposure[asset] = exposure.get(asset, _ZERO) + committed
    # A non-USDT quote used to pay for this buy cannot simultaneously remain in the wallet.
    replaced = min(used.wallet.funding_usdt, proposed_cost)
    if replaced:
        exposure[used.wallet.funding_asset] -= replaced
    total_cost = used.committed_usdt + proposed_cost - replaced
    biggest = sorted(((key, cost) for key, cost in exposure.items() if cost > 0),
                     key=lambda row: (-row[1], row[0]))[:3]
    return total_cost, total_cost * _COMMON_DECLINE, biggest


def moscow_day_start(stamp: float) -> float:
    return datetime.fromtimestamp(stamp, _MOSCOW).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def reservation_exposure(value_usdt: Decimal, risk_usdt: Decimal, native: Decimal,
                         quote_per_usdt: Decimal | None) -> tuple[Decimal, Decimal, Decimal]:
    """Keep a reservation's original floor and apply adverse currency moves when already quoted."""
    if (any(not value.is_finite() or value <= 0 for value in (value_usdt, native))
            or not risk_usdt.is_finite() or risk_usdt < 0
            or (quote_per_usdt is not None and (not quote_per_usdt.is_finite() or quote_per_usdt <= 0))):
        raise MarketError("Не удалось подтвердить стоимость или риск прежнего резерва.")
    if quote_per_usdt is not None and (current := native / quote_per_usdt) > value_usdt:
        return current, risk_usdt * current / value_usdt, native
    return value_usdt, risk_usdt, native


def envelope(
    budget: Decimal, free_quote: Decimal, reserved_quote: Decimal, quote_per_usdt: Decimal,
    daily_limit: Decimal, used: RiskUsage, *, base: str | None = None,
) -> tuple[Decimal, Decimal]:
    amounts = (budget, free_quote, reserved_quote, quote_per_usdt, daily_limit, used.committed_usdt,
               used.open_risk_usdt, used.pending_risk_usdt, used.realized_losses_usdt, used.committed_for_event,
               used.wallet.funding_usdt, *(value for _, value in used.committed_by_base))
    if (any(not value.is_finite() or value < 0 for value in amounts) or quote_per_usdt == 0
            or used.wallet.funding_usdt > used.committed_usdt):
        raise MarketError("Невозможно подтвердить остаток, курс или использованный риск.")
    # Multiple cards for either one asset or one event share one position allowance.
    allocation = budget * _CAPITAL_FRACTION
    by_asset = sum((value for asset, value in used.committed_by_base if asset == base), _ZERO)
    if base and by_asset >= allocation:
        raise MarketError(f"Исчерпан лимит на актив {base} с учётом остатков и резервов.")
    if used.committed_for_event >= allocation:
        raise MarketError("Исчерпан лимит на одно событие с учётом покупок и резервов.")
    # Both scenarios must fit after realised losses. Stop losses and the simultaneous
    # decline describe alternatives, so neither is charged against the other.
    daily_left = daily_limit - used.realized_losses_usdt
    stop_room = daily_left - used.open_risk_usdt - used.pending_risk_usdt
    risk = min(budget * _RISK_FRACTION, stop_room) * quote_per_usdt
    if risk <= 0:
        raise MarketError("Исчерпан дневной запас риска по стопам и реализованным убыткам.")
    shock_limit = daily_left / _COMMON_DECLINE
    committed_after_funding = used.committed_usdt - used.wallet.funding_usdt
    if used.committed_usdt > shock_limit or committed_after_funding >= shock_limit:
        raise MarketError("Общее падение на 5% исчерпывает дневной лимит по учтённым суммам.")
    available = min(
        free_quote - reserved_quote,
        (min(budget, shock_limit) - committed_after_funding) * quote_per_usdt,
        (allocation - max(by_asset, used.committed_for_event)) * quote_per_usdt,
    )
    if available <= 0 or used.committed_usdt > budget:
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

"""Check a manually traded spot plan against its current executable market."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal, localcontext

from market import InstrumentRules, MarketError, OrderBook, _decimal
from strategies import MAX_SPREAD, MIN_NET_PAYOFF

_ZERO = Decimal(0)
_ONE = Decimal(1)
_MAX_SPREAD = Decimal(str(MAX_SPREAD))
_MIN_NET_PAYOFF = Decimal(str(MIN_NET_PAYOFF))


@dataclass(frozen=True, slots=True)
class CheckedPlan:
    price: Decimal
    quantity: Decimal
    average_price: Decimal
    stop: Decimal
    tp1: Decimal
    tp2: Decimal
    tp1_quantity: Decimal
    tp2_quantity: Decimal
    worst_bid: Decimal
    worst_ask: Decimal
    fee_rate: Decimal
    notional_with_cost: Decimal
    stressed_loss: Decimal
    stressed_reward: Decimal
    stressed_ratio: Decimal


def _target_lot_bounds(rules: InstrumentRules, price: Decimal, total_lots: Decimal) -> tuple[Decimal, Decimal]:
    increment = rules.quantity_step
    lot_notional = price * increment
    low = max(_ONE, (rules.min_quantity / increment).to_integral_value(rounding=ROUND_CEILING))
    if rules.min_notional is not None:
        low = max(low, (rules.min_notional / lot_notional).to_integral_value(rounding=ROUND_CEILING))
    high = total_lots
    if rules.max_quantity is not None:
        high = min(high, rules.max_quantity // increment)
    if rules.max_notional is not None:
        high = min(high, rules.max_notional // lot_notional)
    return low, high


def _split_targets(
    rules: InstrumentRules, quantity: Decimal, tp1: Decimal, tp2: Decimal,
) -> tuple[Decimal, Decimal]:
    total_lots = quantity // rules.quantity_step
    first_min, first_max = _target_lot_bounds(rules, tp1, total_lots)
    second_min, second_max = _target_lot_bounds(rules, tp2, total_lots)
    low = max(first_min, total_lots - second_max)
    high = min(first_max, total_lots - second_min)
    if low > high:
        raise MarketError("No feasible partial exit sizes for both targets")
    first = max(low, min(high, total_lots // 2)) * rules.quantity_step
    second = quantity - first
    rules.align_limit(tp1, first)
    rules.align_limit(tp2, second)
    return first, second


def _grid(value: object, rules: InstrumentRules) -> Decimal:
    return (_decimal(value) // rules.tick_size) * rules.tick_size


def require_entry_confirmation(plan: Mapping[str, object], bid: Decimal | float) -> Decimal | None:
    if "confirmation_level" not in plan:
        return None
    level = _decimal(plan["confirmation_level"])
    if _decimal(bid) <= level:
        raise MarketError("Уровень подтверждения входа потерян")
    return level


def checked_plan(
    rules: InstrumentRules, depth: OrderBook, plan: Mapping[str, object], *,
    spendable: Decimal, risk: Decimal,
) -> CheckedPlan:
    """Size at the guarded book and recompute the cost-stressed two-target scenario."""
    if (depth.venue, depth.symbol) != (rules.venue, rules.symbol) or not depth.bids or not depth.asks:
        raise MarketError("Order book market mismatch")
    spendable, risk = _decimal(spendable), _decimal(risk)
    bid, ask = depth.bids[0][0], depth.asks[0][0]
    require_entry_confirmation(plan, bid)
    floor, ceiling, raw_stop = (_decimal(plan.get(key)) for key in ("entry_min", "entry_max", "stop"))
    if not floor <= ask <= ceiling or bid <= raw_stop:
        raise MarketError("Current price outside signal range")
    with localcontext() as ctx:
        ctx.prec = 80
        if not _ZERO <= (ask - bid) / ask <= _MAX_SPREAD:
            raise MarketError("Current spread exceeds strategy limit")
        fee = _decimal(plan.get("fee_rate"), allow_zero=True) + _decimal(
            plan.get("extra_cost_per_side"), allow_zero=True,
        )
        if fee >= _ONE:
            raise MarketError("Invalid combined cost rate")
        limit, stop, tp1, tp2 = (_grid(value, rules) for value in
                                 (ceiling, raw_stop, plan.get("tp1"), plan.get("tp2")))
        if not _ZERO < stop < limit < tp1 <= tp2 or limit < ask:
            raise MarketError("Limits collide after exchange rounding")

        # Allow the same proportional deviation as the existing spread limit on each side of the book.
        ask_cap = min(limit, ask * (_ONE + _MAX_SPREAD))
        bid_floor = bid * (_ONE - _MAX_SPREAD)
        supply = sum((size for price, size in depth.asks if price <= ask_cap), _ZERO)
        sell_depth = sum((size for price, size in depth.bids if price >= bid_floor), _ZERO)
        unit_cost = limit * (_ONE + fee)
        # Size against the poorest exit allowed by the guards before the exact quantity is known.
        minimum_exit = min(stop * (_ONE - _MAX_SPREAD), bid_floor)
        unit_loss = unit_cost - minimum_exit * (_ONE - fee)
        quantity = min(spendable / unit_cost, risk / unit_loss, supply, sell_depth)
        if rules.max_quantity is not None:
            quantity = min(quantity, rules.max_quantity)
        if rules.max_notional is not None:
            quantity = min(quantity, rules.max_notional / limit)
        quantity = (quantity // rules.quantity_step) * rules.quantity_step
        limit, quantity = rules.align_limit(limit, quantity)
        buy = depth.execution(quantity, side="buy")
        sell = depth.execution(quantity, side="sell")
        if buy.worst_price > ask_cap or sell.worst_price < bid_floor:
            raise MarketError("Expected depth execution exceeds slippage limit")

        rules.align_limit(stop, quantity)
        first, second = _split_targets(rules, quantity, tp1, tp2)
        sale_factor = sell.worst_price / bid
        stop_exit = min(stop * sale_factor, sell.worst_price)
        cost = quantity * unit_cost
        loss = cost - quantity * stop_exit * (_ONE - fee)
        reward = (first * tp1 + second * tp2) * sale_factor * (_ONE - fee) - cost
        if loss <= 0 or cost > spendable or loss > risk or reward < loss * _MIN_NET_PAYOFF:
            raise MarketError("Cost-adjusted payoff or risk outside strategy limits")
        return CheckedPlan(limit, quantity, buy.average_price, stop, tp1, tp2, first, second,
                           sell.worst_price, buy.worst_price, fee, cost, loss, reward, reward / loss)

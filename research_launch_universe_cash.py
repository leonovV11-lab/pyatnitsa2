"""Offline spot terms shared by V26 and V27. All quantities in 1e-8 units."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext

from research_launch_adaptive_verify import require

UNIT = 100_000_000
MINIMUM = 10.0
SHARE = Decimal(".01")


def dec(x):
    return Decimal(str(float(x)))


@dataclass(frozen=True)
class Terms:
    slots: int = 4
    weight: float = 0.25
    cap: float = 0.001
    guard: float = 0.005
    fee: float = 0.002
    impact: float = 0.0015
    lag: int = 1
    lifetime: int = 288
    impulse: bool = False


BASE = Terms()
FREE = replace(BASE, fee=0.0, impact=0.0)
V27 = replace(BASE, cap=0.01, guard=0.02, lifetime=72, impulse=True)
ANNUAL = {
    "gate": BASE,
    "narrow": replace(BASE, slots=2, weight=0.5),
    "wide": replace(BASE, slots=8, weight=0.1),
    "raw": BASE,
    "zero": FREE,
    "stress": replace(BASE, fee=0.003, impact=0.003),
    "placebo": BASE,
    "btc": replace(BASE, slots=1, weight=0.9, lifetime=10**9),
}
EVENT = {
    "early": V27,
    "old": replace(V27, cap=0.001),
    "guard": replace(V27, guard=0.005),
    "zero": replace(V27, fee=0.0, impact=0.0),
    "stress": replace(V27, fee=0.003, impact=0.003),
    "late": replace(V27, lag=2),
}


RESPONSE = {
    "agreement": EVENT["guard"],
    "median": EVENT["guard"],
    "rank": EVENT["guard"],
    "placebo": EVENT["guard"],
    "zero": replace(EVENT["zero"], guard=0.005),
    "stress": replace(EVENT["stress"], guard=0.005),
    "late": replace(EVENT["late"], guard=0.005),
}


RECLAIM = {
    "reclaim": RESPONSE["agreement"],
    "immediate": RESPONSE["agreement"],
    **{k: RESPONSE[k] for k in ("zero", "stress", "late")},
}


WEEK = replace(BASE, lifetime=7 * 288)
STRENGTH = {
    "persistent": WEEK,
    "one_day": BASE,
    "protect": replace(WEEK, impulse=True),
    "raw": WEEK,
    "ungated": WEEK,
    "liquid": WEEK,
    "btc": ANNUAL["btc"],
    "zero": replace(WEEK, fee=0.0, impact=0.0),
    "stress": replace(WEEK, fee=0.003, impact=0.003),
    "late": replace(WEEK, lag=2),
}


TIMEOUT = {
    "protect": V27,
    "time": replace(V27, impulse=False),
    "immediate": RECLAIM["immediate"],
    "immediate_time": replace(RECLAIM["immediate"], impulse=False),
    "reclaim": RECLAIM["reclaim"],
    "reclaim_time": replace(RECLAIM["reclaim"], impulse=False),
}


CATCH_UP = replace(BASE, cap=0.01, lifetime=12)
LAG = {
    "lag": CATCH_UP,
    "simple": CATCH_UP,
    "leader": CATCH_UP,
    "zero": replace(CATCH_UP, fee=0.0, impact=0.0),
    "stress": replace(CATCH_UP, fee=0.003, impact=0.003),
    "late": replace(CATCH_UP, lag=2),
    "rolling": CATCH_UP,
}


SHOCK = {
    name: replace(LAG[base], lifetime=24)
    for name, base in {
        "shock": "lag",
        "flow": "lag",
        "bounce": "lag",
        "plain": "lag",
        "zero": "zero",
        "stress": "stress",
        "late": "late",
        "rolling": "rolling",
    }.items()
}


def threshold(close, base, percent, exact=False):
    if exact:
        return dec(close) * 100 <= dec(base) * percent
    return close <= base * (percent / 100)


def profile(study, policy):
    arms = {
        "universe": ANNUAL,
        "impulse": EVENT,
        "recent": EVENT,
        "response": RESPONSE,
        "reclaim": RECLAIM,
        "strength": STRENGTH,
        "timeout": TIMEOUT,
        "lag": LAG,
        "shock": SHOCK,
    }
    if study not in arms or policy not in arms[study]:
        raise ValueError("unknown study or account")
    return arms[study][policy]


def traded(z):
    return bool(z[4] > 0 and z[5] > 0 and z[0] > 0 and z[3] > 0)


@dataclass(frozen=True, slots=True)
class Fill:
    status: str
    price: float = 0.0
    steps: int = 0
    gross_steps: int = 0
    cash: float = 0.0
    fee: float = 0.0
    impact: float = 0.0
    dust: float = 0.0
    gross: float = 0.0
    partial: bool = False


def acquire(c: Terms, reference: float, budget: float, guard, row):
    require(
        math.isfinite(budget + reference) and min(budget, reference) > 0,
        "bad reservation",
    )
    if not traded(guard) or abs(float(guard[3]) / reference - 1) > c.guard + 1e-14:
        return Fill("guard")
    if not traded(row):
        return Fill("absent")
    with localcontext() as ctx:
        ctx.prec = 40
        vol = dec(row[4])
        base = max(dec(row[0]), dec(row[5]) / vol)
        price = base * (1 + dec(c.impact))
        if price > dec(reference) * (1 + dec(c.guard)):
            return Fill("limit")
        want = dec(budget) / price
        n = int(min(want, vol * SHARE) * UNIT)
        spent = n * price / UNIT
        if spent < MINIMUM:
            return Fill("small")
        steps = int(n * (1 - dec(c.fee)))
        fee = spent * dec(c.fee)
        dust = spent - fee - steps * price / UNIT
        if not (
            steps > 0
            and spent <= dec(budget) + Decimal("1e-30")
            and n <= vol * UNIT * SHARE
            and -Decimal("1e-30") <= dust < price / UNIT
        ):
            raise ArithmeticError("inconsistent paid quantity")
        return Fill(
            "bought",
            float(price),
            steps,
            n,
            -float(spent),
            float(fee),
            float((price - base) * steps / UNIT),
            float(max(0, dust)),
            -float(base * steps / UNIT),
            n < int(want * UNIT),
        )


def dispose(c: Terms, left: int, row):
    require(left > 0, "sale without holdings")
    if not traded(row):
        return Fill("absent")
    with localcontext() as ctx:
        ctx.prec = 40
        vol = dec(row[4])
        n = min(left, int(vol * SHARE * UNIT))
        if n <= 0:
            return Fill("small")
        base = dec(row[5]) / vol
        price = base * (1 - dec(c.impact))
        fee = n * price * dec(c.fee) / UNIT
        return Fill(
            "sold",
            float(price),
            n,
            n,
            float(n * price / UNIT - fee),
            float(fee),
            float(n * (base - price) / UNIT),
            0.0,
            float(n * base / UNIT),
            n < left,
        )


def mark(c: Terms, units: int, price: float):
    return units / UNIT * price * (1 - c.impact) * (1 - c.fee)

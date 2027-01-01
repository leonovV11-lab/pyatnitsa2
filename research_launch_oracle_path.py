"""A lower witness for an omniscient trader, never a forecast.

Proposals chosen with floats can only establish a lower witness after
a separate Decimal recheck. The search need not be optimal.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

import numpy as np

from research_launch_fixed_limits import quartile
from research_launch_oracle_market import delay
from research_launch_universe_cash import SHARE, UNIT, dec, traded
from research_launch_universe_features import DAY, HOUR


def settle(x, i, t, s, mode):
    if not (0 <= t and t + delay(mode) <= s < DAY):
        return None
    buy = x[DAY + t + 1, i]
    sell = x[DAY + s, i]
    if not traded(buy) or not traded(sell):
        return None
    with localcontext() as ctx:
        ctx.prec = 55
        price = max(dec(buy[0]), dec(buy[5]) / dec(buy[4])) * Decimal("1.0015")
        after = dec(sell[5]) / dec(sell[4]) * Decimal("0.9985") * Decimal("0.998")
        budget = Decimal(250)
        if mode != "open":
            if t > 22 * HOUR:
                return None
            previous = x[t : t + DAY, i]
            q = previous[:, 5]
            guard = x[t + DAY, i]
            if (
                not np.isfinite(previous).all()
                or not traded(guard)
                or np.min(q[-HOUR:]) <= 0
                or math.fsum(q) < 500000
            ):
                return None
            ref = float(previous[-1, 3])
            hour = math.fsum(q[-HOUR:])
            level = quartile(q)
            if (
                abs(float(guard[3]) / ref - 1) > 0.005 + 1e-14
                or price > dec(ref) * Decimal("1.005")
                or hour < 20000
                or level < 1000
            ):
                return None
            budget = min(budget, dec(min(hour, level)) * SHARE)
        max_sale = int(dec(sell[4]) * SHARE * UNIT)
        # Truncate down, with one extra quantum in reserve for the USDT cap.
        gross = min(
            int(dec(buy[4]) * SHARE * UNIT),
            int(budget * UNIT / price) - 1,
            max_sale * 1000 // 998,
        )
        steps = gross * 998 // 1000
        spent = price * gross / UNIT
        proceeds = after * steps / UNIT
        if (
            gross <= 0
            or not 10 <= spent <= budget
            or not 0 < steps <= max_sale
            or proceeds <= spent
        ):
            return None
        return {
            "t": t,
            "s": s,
            "index": i,
            "gross_steps": gross,
            "steps": steps,
            "spent": float(spent),
            "proceeds": float(proceeds),
            "pnl": float(proceeds - spent),
        }


def example(m, x, mode):
    """Weighted interval scheduling over nonoverlapping round trips.

    Stop proposing earlier trades once a sufficient witness is likely.
    Each reservation is <=250, so profits never fund a larger position.
    """
    cap = m.buys(mode)
    wait = delay(mode)
    future = np.maximum.accumulate(m.sale[::-1], axis=0)[::-1]
    viable = (cap[:-wait] > 10) & (m.acquired[:-wait] * future[wait:] > 1.0)
    best = np.zeros(DAY + 1)
    step = {}
    begin = 0
    for t in np.flatnonzero(viable.any(axis=1))[::-1].tolist():
        begin = t
        # The next available decision may be more than one bar away.
        prev = min(step, default=DAY)
        best[t:prev] = best[prev]
        ids = np.flatnonzero(viable[t])
        start = t + wait
        a = m.acquired[t, ids, None]
        amounts = np.minimum(
            np.minimum(250.0, cap[t, ids, None]), m.sold[start:, ids].T / a
        )
        gain = (a * m.sale[start:, ids].T - 1.0) * amounts
        gain[amounts < 10.0000001] = 0.0
        gain += best[None, start + 1 :]
        n = int(np.argmax(gain))
        j, r = divmod(n, DAY - start)
        value = gain[j, r]
        if value > best[t]:
            best[t] = value
            step[t] = (int(ids[j]), r + start)
        if best[t] >= 50.1:
            break
    result = []
    cursor = begin
    for t in sorted(step):
        if t < cursor:
            continue
        i, s = step[t]
        trade = settle(x, i, t, s, mode)
        if trade is not None:
            result.append(trade)
            cursor = s + 1
    return result

"""V19 shared-cash, marked-to-market spot accounts. No exchange connection."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from research_launch_carry_fills import Fill, buy, live, sale
from research_launch_carry_rank import HOURS, Ranking
from research_launch_day_book import stamp
from research_launch_day_source import DAY
from research_launch_day_trade import BASE, EXIT_BARS, HEAVY, SCALE

START = 1_000.0
POLICIES = ("carry", "screened", "hourly", "forced", "liquid", "stress", "btc")


@dataclass
class Holding:
    order: int
    opened: int
    unit_cost: float
    purchase: Fill
    remain: int
    mark: float
    seen: int
    exit: str = ""
    notice: int = 0
    income: float = 0.0
    settled: int = 0
    sale_gross: float = 0.0
    sale_fee: float = 0.0
    sale_impact: float = 0.0


class Book:
    def __init__(self, policy: str, start: int):
        if policy not in POLICIES or start % DAY != DAY - 36:
            raise ValueError("unknown book or non-midnight opening")
        self.policy = policy
        self.costs = HEAVY if policy == "stress" else BASE
        self.next = start
        self.start = start
        self.closed = False
        self.names: tuple[str, ...] = ()
        self.cash = START
        self.held: dict[int, Holding] = {}
        self.roster: tuple[int, ...] = ()
        self.curve = [self.cash]
        self.orders: list[dict] = []
        self.fills: list[dict] = []
        self.deals: list[dict] = []
        self.days: list[dict] = []
        self.realized = self.fee = self.impact = self.gross = 0.0
        self.opens = 0
        self.turnover = 0.0
        self.blocked = 0
        self.prior = self._counts()
        self.stale = self.longest = self.peak_open = 0

    def _counts(self):
        return {
            "signals": len(self.orders),
            "bought": self.opens,
            "sales": len(self.deals),
            "skipped": self.blocked,
            "parts": len(self.fills),
            "turnover": self.turnover,
            "fee": self.fee,
            "impact": self.impact,
        }

    def _plan(self, r: Ranking, last: bool):
        """Fix every reservation before accessing any part of the new hour."""
        h = (r.tick - self.start) // HOURS
        policy = self.policy
        planned = last or (policy == "forced" and h % 3 == 2)
        if h % 24 == 0:
            self.roster = tuple(map(int, r.targets))
        refresh = h % 24 == 0
        if policy == "btc":
            refresh = True
            desired = (
                [r.names.index("BTCUSDT")]
                if not self.deals and "BTCUSDT" in r.names
                else []
            )
        elif policy == "forced":
            refresh = h % 3 == 0
            desired = list(self.roster)
        elif policy == "liquid":
            desired = r.liquid.tolist()
        else:
            refresh = refresh or policy == "hourly"
            desired = r.targets.tolist()

        for i, p in self.held.items():
            if not p.exit and (planned or (refresh and i not in desired)):
                p.exit = ("terminal" if last else "forced") if planned else "rotation"
                p.notice = r.tick + (
                    HOURS - EXIT_BARS - self.costs.lag if planned else 0
                )
        if planned or not refresh:
            return planned, []
        nav = self.curve[-1]
        if not math.isfinite(nav) or self.cash < -1e-7:
            raise ArithmeticError("negative uncommitted cash")
        available = min(self.cash, self.cash - 0.10 * nav)
        ready = set(map(int, r.index))
        orders = []
        for i in desired:
            if i in self.held:
                continue
            if i not in ready or len(self.held) + len(orders) >= 16:
                self.blocked += 1
                continue
            reserve = min(
                available,
                0.90 * nav
                if policy == "btc"
                else min(0.10 * nav, 0.001 * float(r.hour[i])),
            )
            if reserve < self.costs.minimum:
                self.blocked += 1
                continue
            orders.append((i, reserve))
            available -= reserve
        if (
            len({i for i, _ in orders}) != len(orders)
            or math.fsum(q for _, q in orders) > max(0.0, self.cash - 0.10 * nav) + 1e-8
        ):
            raise ArithmeticError("duplicate or unfunded reservations")
        return planned, orders

    def _record(self, i: int, o: int, f: Fill, end: int, reason: str, notice: int):
        if (notice + self.costs.lag >= end and f.status != "writeoff") or f.lots <= 0:
            raise ArithmeticError("invalid order time or quantity")
        s = -1 if f.status == "bought" else 1
        if abs(f.cash - (s * f.gross - f.impact - f.fee)) > 1e-8:
            raise ArithmeticError("price and cost mismatch")
        self.gross += s * f.gross
        self.turnover += f.gross
        self.cash += f.cash
        self.impact += f.impact
        self.fee += f.fee
        self.fills.append(
            {
                "policy": self.policy,
                "order": o,
                "symbol": self.names[i],
                "notice_tick": notice,
                "end_tick": end,
                "msk": stamp(end),
                "status": f.status,
                "reason": reason,
                "units": f.lots / SCALE,
                "lots": f.lots,
                "price": f.price,
                "capacity": f.capacity,
                "partial": int(f.partial),
                "gross": f.gross,
                "fee": f.fee,
                "impact": f.impact,
                "change": f.cash,
                "cash": self.cash,
            }
        )
        if self.cash < -1e-7:
            raise ArithmeticError("cash overdraft")

    def _purchase(self, r: Ranking, i: int, reserve: float, hour, before: float):
        candles = hour[:, i]
        f = buy(float(r.price[i]), reserve, candles, self.costs)
        order = len(self.orders)
        end = r.tick + self.costs.lag + 1
        prev = candles[self.costs.lag - 1, 3]
        self.orders.append(
            {
                "policy": self.policy,
                "order": order,
                "symbol": self.names[i],
                "tick": r.tick,
                "msk": stamp(r.tick),
                "reference": r.price[i],
                "hour": r.hour[i],
                "start": self.curve[-(self.costs.lag + 1)],
                "free": before,
                "reserve": reserve,
                "guard": prev if np.isfinite(prev) else "",
                "status": f.status,
                "price": f.price,
                "capacity": f.capacity,
                "units": f.lots / SCALE,
                "spent": -f.cash,
                "partial": int(f.partial),
                "end_tick": end if f.lots else "",
            }
        )
        if f.lots:
            if i in self.held:
                raise ArithmeticError("double entry")
            self._record(i, order, f, end, "entry", r.tick)
            self.held[i] = Holding(
                order, end, -f.cash / f.lots, f, f.lots, f.price, end
            )
            self.opens += 1

    def _reduce(self, i: int, p: Holding, end: int, f: Fill, reason: str):
        if f.lots > p.remain or end <= p.opened:
            raise ArithmeticError("invalid liquidation")
        self._record(
            i, p.order, f, end, reason, p.notice if f.status == "sold" else end
        )
        self.realized += f.cash - f.lots * p.unit_cost
        p.remain -= f.lots
        p.income += f.cash
        p.settled += f.lots
        p.sale_gross += f.gross
        p.sale_fee += f.fee
        p.sale_impact += f.impact
        if not p.remain:
            f0 = p.purchase
            pnl = p.income + f0.cash
            gross = p.sale_gross - f0.gross
            fee = p.sale_fee + f0.fee
            drag = p.sale_impact + f0.impact
            if p.settled != f0.lots or abs(pnl - (gross - drag - fee)) > 1e-8:
                raise ArithmeticError("deal mismatch")
            self.deals.append(
                {
                    "policy": self.policy,
                    "order": p.order,
                    "symbol": self.names[i],
                    "buy_tick": p.opened,
                    "end_tick": end,
                    "buy_msk": stamp(p.opened),
                    "end_msk": stamp(end),
                    "reason": reason,
                    "minutes": (end - p.opened) * 5,
                    "units": f0.lots / SCALE,
                    "spent": -f0.cash,
                    "income": p.income,
                    "gross": gross,
                    "fee": fee,
                    "impact": drag,
                    "pnl": pnl,
                    "writeoff": f.lots / SCALE if f.status == "writeoff" else 0.0,
                }
            )
            del self.held[i]

    def _sell_bar(self, i: int, p: Holding, row: np.ndarray, end: int):
        if p.exit:
            f = sale(p.remain, row, self.costs)
            if f.lots:
                self._reduce(i, p, end, f, p.exit)

    def _mark(self, end: int):
        self.peak_open = max(self.peak_open, len(self.held))
        if not self.held:
            value = self.cash
        else:
            age = max(end - p.seen for p in self.held.values())
            self.longest = max(self.longest, age)
            self.stale += int(age > 0)
            value = (
                self.cash
                + sum(p.remain / SCALE * p.mark for p in self.held.values())
                * self.costs.sell
            )
        if not math.isfinite(value) or value < 0 or len(self.held) > 16:
            raise ArithmeticError("invalid account value or position count")
        self.curve.append(value)

    def _check(self):
        raw = sum(p.remain / SCALE * p.mark for p in self.held.values())
        book = sum(p.remain * p.unit_cost for p in self.held.values())
        mark = raw * self.costs.sell
        unrealized = mark - book
        exit_cost = raw - mark
        gross = self.gross + raw
        v = self.curve[-1]
        for other in (
            START + self.realized + unrealized,
            START + gross - self.impact - self.fee - exit_cost,
            self.cash + mark,
        ):
            if not math.isclose(other, v, rel_tol=1e-11, abs_tol=1e-7):
                raise ArithmeticError("portfolio reconciliation failed")
        return raw, mark, unrealized, exit_cost, gross

    def _day(self, end: int):
        _, mark, unrealized, exit_cost, gross = self._check()
        values = np.asarray(self.curve[-DAY - 1 :])
        start = float(values[0])
        if len(values) != DAY + 1 or start <= 0:
            raise ArithmeticError("incomplete day")
        final = self.curve[-1]
        pnl = final - start
        fraction = pnl / start
        counts = self._counts()
        delta = {k: v - self.prior[k] for k, v in counts.items()}
        self.prior = counts
        before = self.days[-1] if self.days else {}
        daily_gross = gross - before.get("gross_total", 0.0)
        change = exit_cost - before.get("exit_cost", 0.0)
        if abs(daily_gross - delta["fee"] - delta["impact"] - change - pnl) > 1e-7:
            raise ArithmeticError("cost attribution mismatch")
        self.days.append(
            dict(
                policy=self.policy,
                date=stamp(end - DAY)[:10],
                start=start,
                end=final,
                pnl=pnl,
                fraction=fraction,
                hit=int(fraction >= 0.05),
                cash=self.cash,
                mark=mark,
                open=len(self.held),
                peak_open=self.peak_open,
                realized=self.realized,
                unrealized=unrealized,
                realized_change=self.realized - before.get("realized", 0.0),
                gross=daily_gross,
                gross_total=gross,
                exit_cost=exit_cost,
                exit_change=change,
                drawdown=float(np.min(values / np.maximum.accumulate(values) - 1)),
                high=float(values.max() / start - 1),
                low=float(values.min() / start - 1),
                stale=self.stale,
                max_stale_minutes=5 * self.longest,
                **delta,
            )
        )
        self.stale = self.longest = self.peak_open = 0

    def _expired(self, p: Holding, end: int):
        return end - p.seen >= DAY

    def step(self, r: Ranking, hour: np.ndarray, *, last: bool = False):
        if (
            self.closed
            or self.next != r.tick
            or hour.shape != (HOURS, len(r.names), 9)
            or (self.names and self.names != r.names)
        ):
            raise ValueError("clock, universe or state changed")
        if not self.names:
            self.names = r.names
        before = self.cash
        planned, orders = self._plan(r, last)
        for offset in range(HOURS):
            end = r.tick + offset + 1
            if offset == self.costs.lag:
                for i, reserve in orders:
                    self._purchase(r, i, reserve, hour, before)
            for i, p in list(self.held.items()):
                row = hour[offset, i]
                if live(row):
                    p.mark = float(row[3])
                    p.seen = end
                # An outstanding order remains active even in the terminal
                # hour. Only newly scheduled closing sales use its last half.
                first = (
                    HOURS - EXIT_BARS
                    if planned and p.notice >= r.tick
                    else self.costs.lag
                )
                if first <= offset < first + EXIT_BARS:
                    self._sell_bar(i, p, row, end)
                stale = self._expired(p, end)
                terminal = last and offset == HOURS - 1
                if stale and p.remain:
                    self.longest = max(self.longest, end - p.seen)
                if p.remain and (stale or terminal):
                    self._reduce(
                        i,
                        p,
                        end,
                        Fill("writeoff", lots=p.remain),
                        "stale" if stale else "terminal",
                    )
            self._mark(end)
        self.next += HOURS
        self.closed = last
        if last and self.held:
            raise ArithmeticError("terminal residue")
        self._check()
        if (self.next - self.start) % DAY == 0:
            self._day(self.next)

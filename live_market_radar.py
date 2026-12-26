"""Observe past spot moves to prioritize chart rechecks. No orders or forecasts."""

import asyncio
import math
import time
from bisect import bisect_right
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from heapq import nlargest

from live_ccxt_market import BatchQuotesUnavailable, CcxtMarket
from market import (
    _MAX_CATALOG_ROWS,
    DEFAULT_QUOTE_MAX_AGE,
    Market,
    MarketError,
    Quote,
    valid_asset_code,
)
from strategies import EXTRA_COST_PER_SIDE

_INTERVAL = 5.0
_HORIZONS = (60, 300)
_HISTORY_LIMIT = int(max(_HORIZONS) / _INTERVAL) + 3
_MIN_MOVE = 0.001
_NOTIFY_INTERVAL = 15.0
_BULLETIN_INTERVAL = 60.0
_BULLETIN_LIMIT = 5
_Session = tuple[int, Market]
_Current = Callable[[], _Session | None]
_History = dict[str, list[tuple[float, float]]]


def _fresh(stamp: float, now: float) -> bool:
    return type(stamp) in (int, float) and 0 < stamp <= now and now - stamp <= DEFAULT_QUOTE_MAX_AGE


def _valid_symbol(symbol: str) -> bool:
    if not isinstance(symbol, str):
        return False
    base, _, quote = symbol.partition("/")
    return valid_asset_code(base) and valid_asset_code(quote) and base != quote


def _valid(q: Quote, symbol: str, venue: str, now: float) -> bool:
    return (
        isinstance(q, Quote) and q.symbol == symbol and q.exchange == venue
        and _fresh(q.observed_at, now) and (q.source_at is None or _fresh(q.source_at, now))
        and all(type(x) in (int, float) and 1e-30 <= x < 1e31 for x in (q.ask, q.bid, q.ask_size, q.bid_size))
        and q.bid <= q.ask
    )


def _stamp(q: Quote) -> float:
    return q.observed_at if q.source_at is None else min(q.observed_at, q.source_at)


def _active(current: _Current) -> _Session | None:
    try:
        return current()
    except Exception:  # noqa: BLE001 - a failed session lookup must invalidate the view
        return None


@dataclass(frozen=True, slots=True)
class RadarSnapshot:
    """A point-in-time view, exclusively for scheduling and retrospective reporting."""

    catalog: int = 0
    quotes: dict[str, Quote] = field(default_factory=dict)
    changes: dict[int, dict[str, float]] = field(default_factory=lambda: {h: {} for h in _HORIZONS})
    priority: tuple[str, ...] = ()
    age_seconds: float | None = None
    errors: int = 0
    consecutive_errors: int = 0
    reason: str = ""

    def metrics(self) -> dict:
        return {
            "catalog": self.catalog, "fresh": len(self.quotes), "age_seconds": self.age_seconds,
            "exchange_clocks": sum(q.source_at is not None for q in self.quotes.values()),
            "measured_60s": len(self.changes[60]), "measured_300s": len(self.changes[300]),
            "priority": len(self.priority), "errors": self.errors,
            "consecutive_errors": self.consecutive_errors, "reason": self.reason,
        }

    def telegram(self) -> str:
        age = "" if self.age_seconds is None else f" · возраст до {self.age_seconds:.1f} с"
        lines = [
            "Обзор спота · наблюдение, не сигнал на покупку.",
            f"Свежие bid/ask {len(self.quotes)}/{self.catalog}{age}.",
        ]
        if self.reason:
            lines.append(self.reason)
        elif not self.quotes:
            lines.append("Ожидаю свежий срез рынка.")
        else:
            lines.append("Прошлые изменения ask → bid с комиссией и проскальзыванием 0,1% на сторону.")
            for horizon, moves in self.changes.items():
                top = nlargest(2, moves, key=moves.__getitem__)
                summary = ", ".join(f"{s} {moves[s]:+.2%}" for s in top) or "собираю историю"
                lines.append(f"За {horizon // 60} мин ({len(moves)} пар) · {summary}")
        if self.errors:
            lines.append(f"Ошибок за сессию {self.errors}.")
        return "\n".join(lines)[:620]


def _measure(
    catalog: tuple[str, ...], rows: Mapping[str, Quote], venue: str, now: float, cost: float,
    previous: RadarSnapshot, history: _History,
) -> tuple[RadarSnapshot, _History]:
    """Run CPU work away from the event loop. Only completed snapshots are published."""
    listed = set(catalog)
    if not isinstance(rows, Mapping) or len(rows) > _MAX_CATALOG_ROWS:
        raise MarketError("Invalid spot quote snapshot")

    view = RadarSnapshot(catalog=len(catalog), errors=previous.errors)
    seen = set()
    for symbol, quote in rows.items():
        if symbol not in listed:
            continue
        if symbol in seen:
            view.quotes.pop(symbol, None)
            continue
        seen.add(symbol)
        if not _valid(quote, symbol, venue, now):
            continue
        prior = previous.quotes.get(symbol)
        if prior is not None and (
            quote.observed_at <= prior.observed_at or _stamp(quote) <= _stamp(prior)
            or (prior.source_at is not None and (quote.source_at is None or quote.source_at <= prior.source_at))
        ):
            continue
        view.quotes[symbol] = quote

    # Missing pairs lose their history. Neither a stale endpoint nor an interrupted
    # sequence of observations may stand in for a continuously observed move.
    updated: _History = {}
    scores = {}
    for symbol, quote in view.quotes.items():
        at = _stamp(quote)
        points = history.get(symbol, [])
        if points and at - points[-1][0] >= 2 * _INTERVAL:
            points = []
        for horizon in _HORIZONS:
            # Take the nearest point *at or before* the target. Never round a
            # shorter observation up to 60 or 300 seconds, or use a late baseline.
            i = bisect_right(points, (at - horizon, math.inf)) - 1
            if i < 0 or at - points[i][0] >= horizon + _INTERVAL:
                continue
            move = quote.bid * (1 - cost) / (points[i][1] * (1 + cost)) - 1
            view.changes[horizon][symbol] = move
            if move >= _MIN_MOVE:
                scores[symbol] = max(scores.get(symbol, 0), move)
        points.append((at, quote.ask))
        del points[:-_HISTORY_LIMIT]
        updated[symbol] = points

    priority = tuple(sorted(scores, key=lambda symbol: (-scores[symbol], symbol)))
    return replace(view, priority=priority), updated


@dataclass(slots=True)
class _PendingMove:
    at: float
    last: float
    entry_at: float = 0.0
    ask: float = 0.0


@dataclass(slots=True)
class RadarOutcomes:
    """Forward quote checks on detected moves. Not fills, subscriber or portfolio PnL."""
    pending: dict[str, _PendingMove] = field(default_factory=dict)
    completed: int = 0
    positive: int = 0
    lost: int = 0
    total: float = 0.0

    def observe(self, view: RadarSnapshot, new: set[str], cost: float) -> None:
        for name, move in tuple(self.pending.items()):
            q = view.quotes.get(name)
            if q is None or not 0 < _stamp(q) - move.last < 2 * _INTERVAL:
                self.lost += 1
                del self.pending[name]
                continue
            at = move.last = _stamp(q)
            target = move.entry_at + 300 if move.entry_at else move.at + 60
            if at < target:
                continue
            if at - target >= _INTERVAL:
                self.lost += 1
            elif not move.entry_at:
                move.ask, move.entry_at = q.ask, at
                continue
            else:
                net = q.bid * (1 - cost) / (move.ask * (1 + cost)) - 1
                self.total += net
                self.completed += 1
                self.positive += int(net > 0)
            del self.pending[name]
        for name in new:
            if name not in self.pending and name in view.quotes:
                at = _stamp(view.quotes[name])
                self.pending[name] = _PendingMove(at, at)

    def summary(self) -> str:
        score = f"в плюсе {self.positive}/{self.completed}, среднее {self.total/self.completed:+.2%}" if self.completed else "ожидаю исходы"
        return (f"Проверка после обнаружения · вход через 1 мин, выход через 5 мин после входа. "
                f"По котировкам с затратами {score}. В работе {len(self.pending)}, "
                f"потеряно при разрывах {self.lost}. Объём и исполнение не проверялись.")


class MarketRadar:
    def __init__(
        self, fee_rate: float, *, clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if type(fee_rate) not in (int, float) or not 0 <= fee_rate < 1 - EXTRA_COST_PER_SIDE:
            raise ValueError("Invalid spot fee rate")
        self._cost = fee_rate + EXTRA_COST_PER_SIDE
        self._clock, self._monotonic, self._sleep = clock, monotonic, sleep
        self._next_notify = -math.inf
        self._subscription: tuple[int, str] | None = None
        self.subscription_version = 0
        self._cooldown: dict[str, float] = {}
        self._next_bulletin = -math.inf
        self._reset(None)

    def _reset(self, session: _Session | None) -> None:
        self._session = session
        self._key = (session[0], session[1].exchange) if session else None
        if self._key != self._subscription:
            self._subscription = None
        self._next_notify = -math.inf
        self._cooldown.clear()
        self._bulletins: dict[str, float] = {}
        self.outcomes = RadarOutcomes()
        self._view = RadarSnapshot()
        self._history: _History = {}
        self._pending: set[str] = set()

    def follow(self, session_id: int, venue: str, enabled: bool) -> None:
        # In-memory and limited to the confirmed session. Never restore an
        # opt-in for a new session, another venue or after a restart.
        key = (session_id, venue)
        if enabled and self._subscription != key:
            self.subscription_version += 1
            self._subscription = key
            # A just-enabled viewer may see this exact fresh snapshot once.
            current = self.snapshot(session_id, venue, now=self._clock())
            until = self._monotonic() + DEFAULT_QUOTE_MAX_AGE
            self._bulletins = dict.fromkeys(current.priority[:_BULLETIN_LIMIT], until)
        elif not enabled and self._subscription == key:
            # A late failure from a previous subscription must not revoke a new one.
            self._subscription = None
            self._bulletins.clear()

    def following(self, session_id: int, venue: str) -> bool:
        return self._subscription == (session_id, venue)

    def defer(self, seconds: int) -> None:
        self._next_bulletin = max(self._next_bulletin, self._monotonic() + seconds)

    def notice_delay(self) -> float | None:
        """Wake at the end of a cooldown even if no further symbol crosses."""
        if not self._bulletins:
            return None
        # The previous snapshot may expire just before its replacement arrives.
        return max(1.0, self._next_bulletin - self._monotonic())

    def notice(self, session_id: int, venue: str) -> str | None:
        now = self._monotonic()
        if self._key != (session_id, venue) or not self.following(session_id, venue):
            return None
        self._bulletins = {s: end for s, end in self._bulletins.items() if end > now}
        if not self._bulletins or now < self._next_bulletin:
            return None
        view = self.snapshot(session_id, venue, now=self._clock())
        self._cooldown = {s: at for s, at in self._cooldown.items() if at > now}
        picked = [s for s in view.priority if s in self._bulletins and s not in self._cooldown]
        if not picked:
            return None
        lines = [f"{venue.upper()} · обзор движения, не сигнал на покупку.",
                 "Изменение от прошлой цены покупки до текущей цены продажи после расчётных затрат."]
        for symbol in picked:
            value, span = max((moves[symbol], h) for h, moves in view.changes.items() if symbol in moves)
            lines.append(f"{symbol} · {value:+.2%} за {span//60} мин")
            self._cooldown[symbol] = now + 300
        # Claim before awaiting Telegram. An unconfirmed receipt must not
        # trigger a repeat of an old price observation.
        self._bulletins.clear()
        self._next_bulletin = now + _BULLETIN_INTERVAL
        lines.append("Движение уже произошло. /radar — последующие проверки. /radar_off — отключить обзоры.")
        return "\n".join(lines)

    def report(self, session_id: int, venue: str, *, now: float) -> str:
        text = self.snapshot(session_id, venue, now=now).telegram()
        if self._key == (session_id, venue):
            text += "\n" + self.outcomes.summary()
        text += ("\n/radar_off — отключить обзоры." if self.following(session_id, venue)
                 else "\n/radar_on — присылать обзоры движений в этой сессии.")
        return text

    def _matches(self, session: _Session | None) -> bool:
        if session is None or self._session is None:
            return session is self._session
        return session[1] is self._session[1] and (session[0], session[1].exchange) == self._key

    def snapshot(self, session_id: int, venue: str, *, now: float) -> RadarSnapshot:
        if self._key != (session_id, venue):
            return RadarSnapshot()
        view = self._view
        quotes = {s: q for s, q in view.quotes.items()
                  if _fresh(q.observed_at, now) and (q.source_at is None or _fresh(q.source_at, now))}
        changes = {h: {s: m for s, m in moves.items() if s in quotes} for h, moves in view.changes.items()}
        age = max((now - _stamp(q) for q in quotes.values()), default=None)
        return replace(view, quotes=quotes, changes=changes, age_seconds=age,
                       priority=tuple(s for s in view.priority if s in quotes))

    async def _poll(self, market: Market) -> tuple[RadarSnapshot, _History]:
        size = self._view.catalog
        try:
            async with asyncio.timeout(_INTERVAL):
                catalog = await market.spot_symbols()
                if (not 0 < len(catalog) <= _MAX_CATALOG_ROWS or len(set(catalog)) != len(catalog)
                        or not all(map(_valid_symbol, catalog))):
                    raise MarketError("Invalid spot catalog")
                size = len(catalog)
                if isinstance(market, CcxtMarket):
                    rows = await market.radar_quotes()
                else:
                    rows = await market.quotes(catalog, require_catalog=True)
                view, history = await asyncio.to_thread(
                    _measure, catalog, rows, market.exchange, self._clock(), self._cost, self._view, self._history,
                )
            if view.quotes:
                return view, history
            reason = "Нет свежих bid/ask с объёмом по обеим сторонам."
        except BatchQuotesUnavailable:
            reason = "Биржа не поддерживает общий срез спотовых bid/ask."
        except TimeoutError:
            reason = "Биржа не ответила вовремя."
        except Exception:  # noqa: BLE001 - isolate driver failures and keep raw responses private
            reason = "Ошибка при получении общего среза спота."
        return RadarSnapshot(catalog=size, errors=self._view.errors + 1,
                             consecutive_errors=self._view.consecutive_errors + 1, reason=reason), {}

    def _publish(self, view: RadarSnapshot, history: _History, notify: Callable[[], None]) -> None:
        self._pending.intersection_update(view.priority)
        new = set(view.priority).difference(self._view.priority)
        self.outcomes.observe(view, new, self._cost)
        self._pending.update(new)
        self._view, self._history = view, history
        now = self._monotonic()
        if self._key is not None and self._subscription == self._key:
            # One bounded digest, independent of chart wake-ups. Keep only
            # continuous, fresh moves and rank them by the latest observation.
            pending = {}
            for symbol in view.priority:
                if self._cooldown.get(symbol, -math.inf) > now:
                    continue
                expiry = (now + _BULLETIN_INTERVAL + _INTERVAL if symbol in new
                          else self._bulletins.get(symbol, -math.inf))
                if expiry > now:
                    pending[symbol] = expiry
                    if len(pending) == _BULLETIN_LIMIT:
                        break
            self._bulletins = pending
        if self._pending and now >= self._next_notify:
            at = self._clock()
            if not any(_fresh(_stamp(view.quotes[s]), at) for s in self._pending):
                return
            self._next_notify = now + _NOTIFY_INTERVAL
            self._pending.clear()
            try:
                notify()
            except Exception:  # noqa: BLE001 - the advisory callback must not stop polling
                self._view = replace(view, errors=view.errors + 1)

    async def run(self, current: _Current, notify: Callable[[], None]) -> None:
        """Poll once per five seconds while active. Back off on failure, never overlap requests."""
        due = 0.0
        try:
            while True:
                session = _active(current)
                if not self._matches(session):
                    self._reset(session)
                    due = 0.0
                if session is None:
                    await self._sleep(1)
                    continue
                started = self._monotonic()
                if started < due:
                    # A paused or switched session must not wait for the old venue's backoff.
                    await self._sleep(min(1.0, due - started))
                    continue

                view, history = await self._poll(session[1])
                active = _active(current)
                if not self._matches(active):
                    self._reset(active)
                    due = 0.0
                    continue
                self._publish(view, history, notify)
                if view.consecutive_errors:
                    due = self._monotonic() + min(60, _INTERVAL * 2 ** min(view.consecutive_errors, 4))
                else:
                    due = started + _INTERVAL
        finally:
            self._reset(None)

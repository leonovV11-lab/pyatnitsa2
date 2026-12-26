"""Use public best quotes only to schedule extra chart checks."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

from market import DEFAULT_QUOTE_MAX_AGE, Quote
from strategies import MAX_SPREAD

EXTRA_CHARTS = 16
MIN_INTERVAL = 15
MAX_INTERVAL = 300


@dataclass(frozen=True, slots=True)
class CoverageStats:
    catalog: int
    comparable: int
    btc_quote: int
    missing_benchmark: int
    scheduled: int
    ready: int
    never_ready: int
    oldest_ready_seconds: float | None
    remaining: int
    last_rotation_seconds: float | None
    exchange_clocks: int
    request_clocks: int
    oldest_quote_seconds: float | None

    def metrics(self):
        return asdict(self)

    def telegram(self):
        if not self.catalog:
            return ""
        rotation = ("первый обход" if self.last_rotation_seconds is None else
                    f"последний обход {self.last_rotation_seconds:.0f} с")
        age = ("нет данных" if self.oldest_ready_seconds is None else f"{self.oldest_ready_seconds:.0f} с")
        return (f"\nСравнимы с BTC {self.comparable}/{self.catalog} · котировка BTC {self.btc_quote}"
                f" · нет ориентира {self.missing_benchmark}."
                f"\nСвежие графики {self.ready}/{self.scheduled} · ещё без данных {self.never_ready}"
                f" · возраст последней проверки до {age} · {rotation}."
                f"\nКотировки с биржевым временем {self.exchange_clocks}"
                f" · только по времени запроса {self.request_clocks}.")


class CatalogCoverage:
    """Track scheduling and successful chart availability separately, per venue."""

    def __init__(self):
        self.catalog: set[str] = set()
        self.comparable: set[str] = set()
        self._last_ready: dict[str, float] = {}
        self._remaining: list[str] = []
        self._rotation_start: float | None = None
        self._last_rotation: float | None = None
        self._quote_remaining: list[str] = []
        self._quote_repeat: tuple[str, ...] = ()
        self._btc_quote = 0
        self._exchange = self._request = 0
        self._oldest_quote: float | None = None

    def begin(self, symbols: Iterable[str], *, now: float, manual: bool = False) -> None:
        self.catalog = set(symbols)
        self.comparable = {
            symbol for symbol in self.catalog
            if not symbol.endswith("/BTC") and (manual or f"BTC/{symbol.partition('/')[2]}" in self.catalog)
        }
        self._btc_quote = sum(s.endswith("/BTC") for s in self.catalog)
        self._last_ready = {s: t for s, t in self._last_ready.items() if s in self.comparable and t <= now}
        self._exchange = self._request = 0
        self._oldest_quote = None
        if self._rotation_start is None or self._rotation_start > now:
            self._rotation_start = now

    def rotate(self, rotating, priority, limit):
        # Snapshot order survives additions, removals and volume reordering.
        # A newly listed symbol joins the next pass, even if it sorts before the cursor.
        active = set(rotating).difference(priority)
        waiting = [s for s in self._remaining if s in active]
        if not waiting:
            waiting = [s for s in rotating if s in active]
        count = max(0, limit - len(priority))
        self._remaining = waiting[count:]
        return (*priority, *waiting[:count])

    def quote_batch(self, symbols, limit=64):
        # Two observations within MAX_INTERVAL are needed to measure a price move.
        # Request only one native CCXT page per scan, repeating it once.
        if self._quote_repeat:
            page = tuple(s for s in self._quote_repeat if s in self.comparable)
            self._quote_repeat = ()
            if page:
                return page
        waiting = [s for s in self._quote_remaining if s in self.comparable]
        if not waiting:
            waiting = [s for s in symbols if s in self.comparable]
        self._quote_repeat = tuple(waiting[:limit])
        self._quote_remaining = waiting[limit:]
        return self._quote_repeat

    def observe_quote(self, quote: Quote, now: float) -> None:
        measured_at = quote.observed_at
        if quote.source_at is None:
            self._request += 1
        else:
            self._exchange += 1
            measured_at = min(measured_at, quote.source_at)
        self._oldest_quote = max(self._oldest_quote or 0, now - measured_at)

    def ages(self, *, now: float) -> dict[str, float | None]:
        return {s: now - self._last_ready[s] if s in self._last_ready else None for s in self.comparable}

    def finish(self, symbols, closed_frames: Mapping, *, now: float) -> CoverageStats:
        # ScanMarket caches only closed frames whose last timestamp matches the boundary.
        # Recheck at completion: a new candle may have closed during the scan.
        boundaries = {"5m": int(now // 300) * 300, "15m": int(now // 900) * 900}
        fresh = {(s, tf) for (s, tf, _), (boundary, frame) in closed_frames.items()
                 if tf in boundaries and boundary == boundaries[tf] and len(frame) >= 30}
        scheduled = set(symbols)
        ready = {s for s in scheduled & self.comparable
                 if all((asset, tf) in fresh for asset in (s, f"BTC/{s.partition('/')[2]}") for tf in boundaries)}
        self._last_ready.update(dict.fromkeys(ready, now))
        if not self._remaining and self._rotation_start is not None and scheduled:
            self._last_rotation = max(0, now - self._rotation_start)
            self._rotation_start = None
        return CoverageStats(
            catalog=len(self.catalog), comparable=len(self.comparable), btc_quote=self._btc_quote,
            missing_benchmark=len(self.catalog) - len(self.comparable) - self._btc_quote,
            scheduled=len(scheduled), ready=len(ready), never_ready=len(self.comparable) - len(self._last_ready),
            oldest_ready_seconds=now - min(self._last_ready.values()) if self._last_ready else None,
            remaining=len(self._remaining), last_rotation_seconds=self._last_rotation,
            exchange_clocks=self._exchange, request_clocks=self._request, oldest_quote_seconds=self._oldest_quote,
        )


@dataclass(frozen=True, slots=True)
class SweepResult:
    fresh: int
    tight: int
    rising: int
    extra: tuple[str, ...]
    returned: int


@dataclass(frozen=True, slots=True)
class EntryWatch:
    lower: float
    upper: float
    stop: float
    expires: float
    observed: float


def _valid(q: Quote, venue: str, symbol: str, now: float) -> bool:
    return (
        q.exchange == venue and q.symbol == symbol
        and 0 <= now - q.observed_at <= DEFAULT_QUOTE_MAX_AGE
        and (q.source_at is None or -1 <= now - q.source_at <= DEFAULT_QUOTE_MAX_AGE)
        and all(math.isfinite(x) and x > 0 for x in (q.bid, q.ask, q.bid_size, q.ask_size))
        and q.bid <= q.ask
    )


class MarketSweep:
    def __init__(self, venue: str):
        self.venue = venue
        self.coverage = CatalogCoverage()
        self._anchors: dict[str, Quote] = {}
        self.waiting: dict[str, EntryWatch] = {}
        self.cancelled: dict[str, float] = {}

    def check_stop(self, symbol: str, quote: Quote, *, now: float) -> None:
        watch = self.waiting.get(symbol)
        if (watch and now < watch.expires and quote.observed_at > watch.observed
                and _valid(quote, self.venue, symbol, now) and quote.bid <= watch.stop):
            self.cancelled[symbol] = watch.expires
            del self.waiting[symbol]

    def select(self, catalog: set[str], books: Mapping[str, Quote], scheduled: Iterable[str],
               *, now: float) -> SweepResult:
        """Compare at most five minutes apart, keeping one reference per listed pair."""
        self._anchors = {s: q for s, q in self._anchors.items()
                         if s in catalog and 0 <= now - q.observed_at <= MAX_INTERVAL + DEFAULT_QUOTE_MAX_AGE}
        self.waiting = {s: w for s, w in self.waiting.items() if s in catalog and now < w.expires}
        self.cancelled = {s: end for s, end in self.cancelled.items() if s in catalog and now < end}
        rising = []
        returned = []
        fresh = tight = 0
        for symbol, quote in books.items():
            if symbol not in catalog or not _valid(quote, self.venue, symbol, now):
                continue
            fresh += 1
            self.coverage.observe_quote(quote, now)
            self.check_stop(symbol, quote, now=now)
            watch = self.waiting.get(symbol)
            if (quote.ask - quote.bid) / quote.ask > MAX_SPREAD:
                continue
            tight += 1
            if (watch and quote.observed_at > watch.observed and watch.lower <= quote.ask <= watch.upper
                    and f"BTC/{symbol.partition('/')[2]}" in catalog):
                returned.append((watch.expires, symbol))
            previous = self._anchors.get(symbol)
            if previous is not None:
                if (quote.observed_at - previous.observed_at < MIN_INTERVAL
                        or (previous.source_at is not None and
                            (quote.source_at is None or quote.source_at <= previous.source_at))):
                    continue
                # Require a move across the spread and an available same-quote benchmark.
                if (quote.observed_at - previous.observed_at <= MAX_INTERVAL and symbol not in self.cancelled
                        and quote.bid > previous.ask and f"BTC/{symbol.partition('/')[2]}" in catalog):
                    rising.append((1 - quote.bid / previous.ask, symbol))
            self._anchors[symbol] = quote

        scheduled = set(scheduled)
        extra = []
        seen_bases = set()
        for _, symbol in (*sorted(returned), *sorted(rising)):
            base = symbol.partition("/")[0]
            if symbol in scheduled or base in seen_bases:
                continue
            seen_bases.add(base)
            extra.append(symbol)
            if len(extra) >= EXTRA_CHARTS:
                break
        # A scheduled check may still fail to fetch candles, a fresh price or the wallet.
        # Clear the watch on issue, cancellation or expiry only.
        return SweepResult(fresh, tight, len(rising), tuple(extra), sum(s in extra for _, s in returned))

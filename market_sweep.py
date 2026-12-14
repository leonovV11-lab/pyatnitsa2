"""Use public best quotes only to schedule extra chart checks."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from market import DEFAULT_QUOTE_MAX_AGE, Quote
from strategies import MAX_SPREAD

EXTRA_CHARTS = 16
MIN_INTERVAL = 15
MAX_INTERVAL = 300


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

"""Verify additional spot data connections before admitting them to a live session."""

import asyncio

from live_ccxt_market import CcxtMarket, resolve_ccxt_exchange
from market import Market, MarketError


class PublicVenueRegistry:
    def __init__(self, markets: dict[str, Market]):
        self.markets = markets
        self._added: list[CcxtMarket] = []
        self._lock = asyncio.Lock()

    async def load(self, name: str) -> str | None:
        if name in self.markets:
            return name
        venue = resolve_ccxt_exchange(name)
        if venue is None:
            return None
        async with self._lock:
            if venue in self.markets:
                return venue
            market = CcxtMarket(venue)
            verified = False
            try:
                async with asyncio.timeout(18):
                    await market.verify()
                verified = True
            except TimeoutError:
                raise MarketError("Public venue preflight timed out") from None
            finally:
                if not verified:
                    await market.close()
            self.markets[venue] = market
            self._added.append(market)
            return venue

    async def close(self) -> None:
        await asyncio.gather(*(market.close() for market in self._added), return_exceptions=True)

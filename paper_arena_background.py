"""Automatic history-only arena for a confirmed analytical session."""

import asyncio
import re
import time
from dataclasses import dataclass

from early_feeds import OKX, _get
from news_journal import emit
from paper_arena100 import run_arena
from paper_arena_telegram import build_replay, closed_candles

_BTC_LIKE = re.compile(r"[A-Z0-9]{1,16}/USDT")
_BATCH = 4
_PAUSE = 30


@dataclass
class SessionScan:
    session_id: int
    symbols: tuple
    cursor: int = 0
    completed: int = 0
    unavailable: int = 0


class BackgroundPaperArena:
    def __init__(self, public, is_active):
        self.public = public
        self.is_active = is_active
        self.current = None
        self.wake = asyncio.Event()

    def update(self, session_id, symbols):
        if not self.is_active(session_id):
            return
        selected = tuple(sorted({s for s in symbols if isinstance(s,str) and _BTC_LIKE.fullmatch(s)}))
        if self.current is not None and self.current.session_id == session_id:
            if self.current.symbols != selected:
                self.current.symbols = selected
                self.current.cursor %= max(1,len(selected))
            if selected:
                self.wake.set()
            return
        self.current = SessionScan(session_id, selected)
        if selected:
            self.wake.set()

    def clear(self):
        self.current = None

    def summary(self, session_id):
        s = self.current
        if s is None or s.session_id != session_id or not self.is_active(session_id):
            return ""
        return (f" Арена (бумажная): {len(s.symbols)} пар в очереди; "
                f"разборов {s.completed}, недоступно {s.unavailable}.")

    async def _prepare(self, symbol):
        pair = symbol.replace("/","-")
        rows = await _get(self.public,OKX+"market/candles",instId=pair,bar="15m",limit=300)
        try:
            snapshot,_ = build_replay(pair,closed_candles(rows,time.time()))
            return snapshot
        except (ValueError,TypeError,IndexError,OverflowError):
            return None

    async def step(self):
        s = self.current
        if s is None or not s.symbols or not self.is_active(s.session_id):
            return False
        # Rotate all eligible symbols, not just the current live candidate list.
        count = min(_BATCH,len(s.symbols))
        batch = [s.symbols[(s.cursor+i)%len(s.symbols)] for i in range(count)]
        s.cursor = (s.cursor+count)%len(s.symbols)
        try:
            async with asyncio.timeout(14):
                candidates = await asyncio.gather(*(self._prepare(symbol) for symbol in batch))
                if self.current is not s or not self.is_active(s.session_id):
                    return False
                snapshots = [x for x in candidates if x is not None]
                results = await asyncio.to_thread(run_arena,snapshots,max_workers=2,spawn=True) if snapshots else {}
        except (TimeoutError,ValueError,RuntimeError,OSError,ArithmeticError):
            results = {}
        # The session may have ended while public data or workers were in flight.
        if self.current is not s or not self.is_active(s.session_id):
            return False
        s.completed += len(results)
        s.unavailable += len(batch)-len(results)
        emit({"type":"paper_arena_batch","requested":len(batch),"replayed":len(results),
              "forecasts":sum(x["finished_forecasts"] for x in results.values()),
              "mode":"history_only","catalog":len(s.symbols)})
        return True

    async def run(self):
        while True:
            self.wake.clear()
            if await self.step():
                await asyncio.sleep(_PAUSE)
                continue
            await self.wake.wait()

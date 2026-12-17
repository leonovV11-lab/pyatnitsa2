import unittest
from unittest.mock import AsyncMock, patch

from paper_arena_telegram import (
    HORIZON,
    STEP,
    arena_owner_reply,
    build_replay,
    closed_candles,
)

START = STEP * 100_000

def rows():
    return [[str((START+i*STEP)*1000),"0","0","0",str(100+i),"0","0","0","1"]
            for i in range(300)]

class ReplayTests(unittest.IsolatedAsyncioTestCase):
    def test_future_or_missing_confirmed_bar_fails_closed(self):
        items=rows()
        for bad in (items[:100]+items[101:], items+[items[0]], items):
            now=START+STEP*(299 if bad is items else 300)
            with self.assertRaises(ValueError):
                closed_candles(bad,now)

    def test_outcome_horizon_never_enters_worker_input(self):
        bars=closed_candles(rows()[::-1],START+STEP*300)
        snapshot, actual=build_replay("DEMO-USDT",bars)
        self.assertEqual(len(snapshot.closes),300-HORIZON)
        self.assertEqual(snapshot.closes[-1],bars[-HORIZON-1][1])
        self.assertAlmostEqual(actual,100*(399/391-1))

    async def test_unavailable_public_quotes_never_claim_success(self):
        with patch("paper_arena_telegram._get",new=AsyncMock(return_value=None)):
            self.assertIn("Расчёт не запущен",await arena_owner_reply("/arena_paper BTC"))

    async def test_demo_runs_the_full_local_cast(self):
        r=await arena_owner_reply("/arena_paper")
        self.assertIn("100/100",r)
        self.assertIn("Вымышленные данные",r)
        self.assertIn("Не сигнал на покупку",r)

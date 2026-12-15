import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from paper_arena_background import BackgroundPaperArena


class BackgroundTests(unittest.IsolatedAsyncioTestCase):
    async def test_auto_starts_on_session_and_rotates_public_catalog(self):
        active = {1}
        arena = BackgroundPaperArena(None,active.__contains__)
        prepare = AsyncMock(side_effect=lambda s: SimpleNamespace(asset=s))

        def run(snapshots, **_):
            return {s.asset:{"finished_forecasts":100} for s in snapshots}

        arena._prepare = prepare
        self.assertFalse(await arena.step())
        arena.update(99,["BTC/USDT"])
        self.assertIsNone(arena.current)
        with (patch("paper_arena_background.run_arena",side_effect=run),
              patch("paper_arena_background.emit") as log):
            arena.update(1, ["SOL/USDT","ADA/USDT","BTC/USDT","DOGE/USDT","ETH/USDT","BTC/USDT","IGNORE/USDC"])
            self.assertTrue(await arena.step())
            self.assertTrue(await arena.step())
        self.assertEqual(len({x.args[0] for x in prepare.await_args_list}),5)
        self.assertIn("5 пар",arena.summary(1))
        self.assertEqual(log.call_args_list[0].args[0]["forecasts"],400)
        active.clear()
        self.assertFalse(await arena.step())
        self.assertEqual(arena.summary(1),"")

    async def test_old_session_results_are_discarded(self):
        active = {1}
        arena = BackgroundPaperArena(None,active.__contains__)
        arena.update(1,["BTC/USDT"])
        fetched = asyncio.Event()
        resume = asyncio.Event()

        async def hold(_):
            fetched.set()
            await resume.wait()
            return SimpleNamespace(asset="BTC/USDT")

        arena._prepare = hold
        with (patch("paper_arena_background.run_arena") as run,
              patch("paper_arena_background.emit") as log):
            task=asyncio.create_task(arena.step())
            await fetched.wait()
            active.clear()
            resume.set()
            self.assertFalse(await task)
        run.assert_not_called()
        log.assert_not_called()

    async def test_missing_public_data_never_requests_account_or_reports_forecasts(self):
        arena = BackgroundPaperArena(None,lambda s:s==1)
        arena.update(1,["BTC/USDT"])
        with (patch("paper_arena_background._get",new=AsyncMock(return_value=None)) as public,
              patch("paper_arena_background.run_arena") as run,
              patch("paper_arena_background.emit") as log):
            self.assertTrue(await arena.step())
        public.assert_awaited_once()
        self.assertIn("/market/candles",public.call_args.args[1])
        run.assert_not_called()
        self.assertEqual(log.call_args.args[0]["forecasts"],0)

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from live_execution_ledger import ExecutionLedger
from live_market_radar import RadarSnapshot
from live_position_ops import PositionOperations
from live_session import SessionJournal
from market import Market, Quote
from news_live import LiveJournal, LiveMonitor


class RadarWiringTests(unittest.IsolatedAsyncioTestCase):
    def test_native_book_duplicate_invalidates_ambiguous_symbol(self):
        market = Market(None, "binance")
        instruments = {"BTC/USDT": "BTCUSDT", "ETH/USDT": "ETHUSDT"}
        row = {
            "symbol": "BTCUSDT",
            "bidPrice": "100",
            "askPrice": "101",
            "bidQty": "1",
            "askQty": "2",
        }
        self.assertEqual(
            list(
                market._parse_quotes(
                    [row, {**row, "symbol": "ETHUSDT"}, row, row],
                    instruments,
                    time.time(),
                )
            ),
            ["ETH/USDT"],
        )

    async def test_active_session_market_callback_and_ranking_without_repoll(self):
        with TemporaryDirectory() as root:
            j = LiveJournal(Path(root) / "history.db")
            sessions = SessionJournal(j.connect)
            market = Market(None, "okx", all_spot=True)
            markets = {"okx": market}
            ops = PositionOperations(
                ExecutionLedger(j.connect),
                sessions,
                "one",
                markets,
                {},
                j.setup_current,
            )
            monitor = LiveMonitor(
                None,
                None,
                j,
                SimpleNamespace(venue="okx", symbols=[]),
                publisher=SimpleNamespace(route="one"),
                sessions=sessions,
                markets=markets,
                position_ops=ops,
                all_pairs=True,
                technical_fee_rate=0.002,
            )
            self.assertIsNone(monitor.radar_session())
            answer = await ops.command("/radar")
            assert answer is not None
            self.assertIn("/start", answer.text)
            now = time.time()
            for i, text in enumerate(
                ("/start", "OKX, 500 USDT, 12ч", "Нет активов", "Начать"), 1
            ):
                sessions.handle("one", i, text, as_of=now)
            active = sessions.active("one", as_of=now)
            assert active is not None
            self.assertEqual(monitor.radar_session(), (active.id, market))
            with patch("news_live.time.time", return_value=now - 1):
                self.assertIsNone(monitor.radar_session())
            self.assertIsNone(sessions.active("one", as_of=now - 0.1))
            monitor.sweep_session = active.id
            catalog = ("BTC/USDT", "ETH/USDT", *(f"C{i}/USDT" for i in range(100)))
            focus = catalog[-1]
            books = {
                s: Quote(s, "okx", 100.0, 100.01, 50.0, 20.0, now) for s in catalog
            }
            view = RadarSnapshot(catalog=len(catalog), quotes=books, priority=(focus,))
            radar = Mock()
            radar.snapshot.return_value = view
            radar.report.return_value = view.telegram()
            ops.radar = monitor.radar = radar
            with (
                patch.object(market, "quotes", new=AsyncMock()) as quotes,
                patch.object(
                    market, "spot_symbols", new=AsyncMock(return_value=catalog)
                ),
                patch.object(market, "universe", new=AsyncMock(return_value=())),
            ):
                selected = await monitor.scan_symbols()
                self.assertIn(focus, selected[:8])
                self.assertEqual(len(selected), len(set(selected)))
                quotes.assert_not_awaited()
                # Ineligible leaders must not use the slots for priority chart checks.
                radar.snapshot.return_value = RadarSnapshot(
                    catalog=len(catalog),
                    quotes=books,
                    priority=("A/BTC", "B/BTC", "C/BTC", focus),
                )
                ranked = await monitor.scan_symbols(tuple(f"C{i}" for i in range(24)))
                self.assertIn(focus, ranked[:8])
            message = await ops.command("/radar")
            assert message is not None
            self.assertIn("102/102", message.text)
            self.assertIn("наблюдение", message.text)
            self.assertEqual(radar.snapshot.call_args.args, (active.id, "okx"))
            self.assertEqual(radar.report.call_args.args, (active.id, "okx"))
            with patch.dict(ops.markets, clear=True):
                pending = await ops.command("/radar_on")
                assert pending is not None
                self.assertIn("не подключена", pending.text)
                radar.follow.assert_not_called()
            await ops.command("/radar_on")
            radar.follow.assert_called_with(active.id, "okx", True)
            await ops.command("/radar_off")
            radar.follow.assert_called_with(active.id, "okx", False)
            sessions.handle("one", 5, "/stop", as_of=now + 1)
            with patch("time.time", return_value=now + 2):
                self.assertIsNone(monitor.radar_session())
                after = await ops.command("/radar")
                assert after is not None
                self.assertIn("/start", after.text)

# Обзор 10 000 пар · локальная проверка

26 декабря 2026. [Проверенная версия проекта](https://github.com/leonovV11-lab/pyatnitsa2/tree/8859503431beb567566daf5daf18f621bd18ec5a) · [Результаты исторических симуляций](https://github.com/leonovV11-lab/pyatnitsa2/blob/8859503431beb567566daf5daf18f621bd18ec5a/RADAR_RESULTS.md)

**Обработаны 1 720 000 синтетических записей котировок.** Каждый из двух адаптеров получил 86 полных срезов по 10 000 пар. На один шаг уходил один общий запрос цен. Дополнительно по одному разу загружен каталог каждого адаптера. Проверка охватывает построение входных записей в памяти, разбор котировок, расчёт изменений на двух интервалах, проверку исходов и подготовку текста. Команды пользователю не отправлялись.

| Адаптер | Медиана, мс | 95-й процентиль, мс | Максимум, мс | Проверено движений | Потеряно |
|---|---:|---:|---:|---:|---:|
| OKX | 180,0 | 252,9 | 313,5 | 10 000 | 0 |
| Binance | 156,1 | 218,9 | 233,2 | 10 000 | 0 |

Срезы размечены с шагом пять секунд, без реального ожидания. На 60-й секунде цена всех монет одновременно поднимается и затем остаётся на одном уровне. Радар замечает событие при появлении минутной истории и снова, когда становится доступно сравнение за пять минут на 300-й секунде. В первых двух сводках разные группы по пять монет. Проверка будущего движения ведётся для всех 10 000 пар, без задвоения. После минутного ожидания входа и пяти минут наблюдения **ноль** положительных исходов с учётом затрат, что соответствует постоянной после скачка цене. Старые и чужие сессии не получили доступ к срезу.

В первом варианте стенда проверялась гипотеза об одном событии. После выявления второго временного интервала проверены оба времени и отсутствие повторов одних и тех же пяти монет. Код радара для этого теста не менялся.

**Ограничения.** Запросы подменены локальными ответами в формате соответствующей биржи. Это проверка кода при каталоге максимального допустимого размера. Она не воспроизводит ограничения API, сетевые задержки, реальный стакан или Telegram. Скорость локального компьютера отличается от производительности Railway. Не измерялась проверка 10 000 подробных графиков каждые пять секунд. Такие графики обслуживаются отдельной очередью.

## Воспроизведение

Сохраните блок ниже в отдельный файл `radar_load.py`. Запускайте из корня проверенной версии репозитория с её зависимостями через `python -B radar_load.py`. Время работы зависит от компьютера. Скрипт разрешает локальную связь внутри Python для цикла событий Windows и запрещает внешние подключения.

```python
"""Offline load test. Start with Python 3.13 in the repository root."""

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))


def offline(event, args):
    if event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
        # On Windows, asyncio's wake-up mechanism uses a local socket pair.
        address = args[0] if event == "socket.getaddrinfo" else args[1][0]
        if address in ("127.0.0.1", "::1", "localhost"):
            return
        raise PermissionError("offline test")


sys.addaudithook(offline)

from market import Market
from live_market_radar import MarketRadar


async def run(venue):
    start = 1_800_000_000.0
    symbols = [f"TEST{i:05}" for i in range(10000)]
    clock = 0
    paths = []
    stamps = []
    counts = []
    notices = []
    picked = set()

    def now():
        return start + clock

    async def get(path, **kw):
        paths.append(path)
        if path == "/api/v5/public/instruments":
            return [
                {
                    "baseCcy": s,
                    "quoteCcy": "USDT",
                    "instId": s + "-USDT",
                    "instType": "SPOT",
                    "state": "live",
                }
                for s in symbols
            ], now()
        if path == "/api/v3/exchangeInfo":
            return {
                "symbols": [
                    {
                        "baseAsset": s,
                        "quoteAsset": "USDT",
                        "symbol": s + "USDT",
                        "status": "TRADING",
                        "isSpotTradingAllowed": True,
                    }
                    for s in symbols
                ]
            }, now()
        bid, ask = ("99.99", "100") if clock < 60 else ("102", "102.01")
        if path == "/api/v5/market/tickers":
            ts = str(int(1000 * now()))
            return [
                {
                    "instId": s + "-USDT",
                    "bidPx": bid,
                    "askPx": ask,
                    "bidSz": "8",
                    "askSz": "9",
                    "ts": ts,
                }
                for s in symbols
            ], now()
        if path == "/api/v3/ticker/bookTicker":
            assert "symbols" not in kw
            return [
                {
                    "symbol": s + "USDT",
                    "bidPrice": bid,
                    "askPrice": ask,
                    "bidQty": "8",
                    "askQty": "9",
                }
                for s in symbols
            ], now()
        raise AssertionError("unexpected request")

    m = Market(None, venue, all_spot=True)
    m._get = get
    r = MarketRadar(0.002, clock=now, monotonic=lambda: clock)
    r._reset((1, m))
    r.follow(1, venue, True)
    times = []
    with patch("market.time.time", now):
        for i in range(86):
            clock = 5 * i
            t0 = time.perf_counter()
            view, history = await r._poll(m)
            r._publish(view, history, lambda: stamps.append(clock))
            snap = r.snapshot(1, venue, now=now())
            n = r.notice(1, venue)
            if n:
                notices.append(clock)
                assert n.count("/USDT") == 5
                pairs = {s.split(" ")[0] for s in n.splitlines() if "/USDT" in s}
                assert len(pairs) == 5 and picked.isdisjoint(pairs)
                picked.update(pairs)
            times.append((time.perf_counter() - t0) * 1000)
            assert view.catalog == len(snap.quotes) == 10000, (
                venue,
                clock,
                view.reason,
                len(snap.quotes),
            )
            assert snap.errors == 0 and len(paths) == i + 2
            if clock >= 60:
                assert len(snap.changes[60]) == 10000
            if clock >= 300:
                assert len(snap.changes[300]) == 10000
            counts.append(len(snap.priority))
        assert not r.snapshot(1, venue, now=now() + 6).quotes
        assert not r.snapshot(2, venue, now=now()).quotes
        assert len(paths) == 87 and counts[12] == 10000 and max(counts) == 10000
        assert r.outcomes.completed == 10000 and r.outcomes.lost == 0
        # A single jump has two independently observed horizons. The five-minute
        # series becomes available only at t=300. It cannot repeat the previous
        # five symbols still in cooldown, nor double-count ongoing forward checks.
        print("trigger times", notices, stamps, file=sys.stderr, flush=True)
        assert notices == [60, 300] and stamps == [60, 300], (notices, stamps)
        assert r.outcomes.positive == 0
    return dict(
        venue=venue,
        quotes=86 * 10000,
        snapshots=86,
        pairs=10000,
        one_catalog=len(paths) - 86,
        quote_calls=len(paths) - 1,
        peak_candidates=max(counts),
        notice_times=notices,
        checked_forward=r.outcomes.completed,
        lost=r.outcomes.lost,
        p50_ms=statistics.median(times),
        p95_ms=statistics.quantiles(times, n=20)[18],
        max_ms=max(times),
    )


if __name__ == "__main__":
    for name in ("okx", "binance"):
        print(json.dumps(asyncio.run(run(name))), flush=True)
```

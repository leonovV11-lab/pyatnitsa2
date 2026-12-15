"""Owner-invoked paper replay. Public candles only, no account or order access."""

import asyncio
import math
import re
import time
from datetime import datetime, timezone

import aiohttp

from early_feeds import OKX, _get
from paper_arena100 import Snapshot, run_arena

STEP = 900
HORIZON = 8
COST_PCT = 0.35
_PAIR = re.compile(r"[A-Z0-9]{1,16}(?:[-/]USDT)?")


def closed_candles(rows, now):
    if not isinstance(rows, list) or len(rows) > 300:
        raise ValueError("unexpected candle payload")
    bars = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 9:
            raise ValueError("malformed bar")
        if row[-1] != "1":
            continue
        t_ms, price = int(row[0]), float(row[4])
        t, rem = divmod(t_ms, 1000)
        if rem or t <= 0 or t % STEP or t+STEP > now or t in bars or not 0 < price < math.inf:
            raise ValueError("invalid closed bar")
        bars[t] = price
    ordered = sorted(bars.items())
    if len(ordered) < 280 or any(b[0]-a[0] != STEP for a,b in zip(ordered,ordered[1:])):
        raise ValueError("insufficient contiguous history")
    return ordered


def build_replay(pair, bars):
    past = bars[:-HORIZON]
    at = past[-1][0]+STEP
    snapshot = Snapshot(pair, tuple(p for _,p in past), at, (), COST_PCT, HORIZON)
    observed = 100*(bars[-1][1]/past[-1][1]-1)
    return snapshot, observed


def render_report(result, snapshot, observed, *, demo):
    if demo:
        label = "Вымышленные данные"
    else:
        at = datetime.fromtimestamp(snapshot.as_of,timezone.utc).strftime("%d.%m %H:%M UTC")
        label = f"{snapshot.asset}; исторический срез {at}"
    lines = ["Арена 100 · бумажный разбор", label,
             f"Расчётов: {result['finished_forecasts']}/{result['cast']}; финалистов: {len(result['finalists'])}."]
    scenarios = result["descriptive_scenarios_net_long_pct"]
    if scenarios is None:
        lines.append("Сценария нет: расчёты не превзошли базовую модель на проверенных отрезках.")
    else:
        lo,mid,hi = scenarios
        lines.append(f"Сценарии на 2 ч, после модельных издержек: {lo:+.2f}% / {mid:+.2f}% / {hi:+.2f}%.")
    if observed is not None:
        lines.append(f"Фактическое движение за уже прошедшие 2 ч: {observed:+.2f}% до издержек.")
    lines.append("0,35% на круг — допущение симуляции, не тариф биржи.")
    if result["checks"]["missing_required"]:
        lines.append("Полный допуск не пройден: нет проверенного стакана, новостей и контекста риска.")
    lines.append("Не сигнал на покупку. Аккаунт и заявки не используются.")
    return "\n".join(lines)


async def arena_owner_reply(command):
    fields = command.split()
    if len(fields) > 2:
        return "Формат: /arena_paper BTC или /arena_paper для демо."
    observed = None
    demo = len(fields) == 1
    try:
        if demo:
            closes = tuple(100+i*.013+2*math.sin(i/9)+.4*math.cos(i/17) for i in range(600))
            snapshot = Snapshot("DEMO",closes,10_000,(),COST_PCT,HORIZON)
        else:
            symbol = fields[1].upper()
            if not _PAIR.fullmatch(symbol):
                return "Формат: /arena_paper BTC или /arena_paper BTC-USDT."
            base = re.split("[-/]",symbol)[0]
            pair = f"{base}-USDT"
            async with aiohttp.ClientSession() as session:
                rows = await _get(session,OKX+"market/candles",instId=pair,bar="15m",limit=300)
            if rows is None:
                return "Арена: публичные свечи недоступны. Расчёт не запущен."
            bars = closed_candles(rows,time.time())
            snapshot, observed = build_replay(pair,bars)
        result = await asyncio.wait_for(asyncio.to_thread(
            run_arena,[snapshot],max_workers=2,spawn=True), timeout=12)
        return render_report(result[snapshot.asset],snapshot,observed,demo=demo)
    except (ValueError,TypeError,RuntimeError,OSError,TimeoutError):
        return "Арена: не удалось завершить бумажный разбор. Ничего не выставлено."

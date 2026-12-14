"""Forward-only shadow observations. This module cannot queue actionable Telegram cards."""

import json
import math
import re
import time
from contextlib import closing
from dataclasses import asdict

from early_feeds import Context, collect_context
from early_strategy import (
    HISTORY,
    STEP,
    STRATEGY,
    Candle,
    Idea,
    early_candidate,
    history_gate,
)
from market import DEFAULT_QUOTE_MAX_AGE

HORIZON = 7200
GRACE = 180
SLIPPAGE = 0.00075
SOURCES = {"fed", "ecb", "boe", "boj", "bea", "bls", "sec", "nvidia", "eucommission", "unpress", "eia"}
RISK = re.compile(r"\b(?:halt|suspend(?:ed)?|breach|fraud|sanctions?|embargo|exploit|bank failure|ban)\b", re.IGNORECASE)


def news_context(symbol, events, *, now):
    """Only confirmed first-party items still present in the current source snapshot."""
    base = symbol.split("/")[0]
    tokens = {"BTC": "BTC|bitcoin", "ETH": "ETH|ethereum|ether", "SOL": "SOL|solana"}.get(base, re.escape(base))
    findings = []
    for row in events:
        if (row["source"] not in SOURCES or not row["published_at"] <= row["known_at"] <= now
                or now - row["published_at"] > 5400):
            continue
        title = row["title"]
        # Ambiguous asset codes require an explicit cashtag or USDT pair.
        named = (re.search(rf"\b(?:{tokens})\b", title, re.IGNORECASE) if base in {"BTC", "ETH", "SOL"}
                 else re.search(rf"(?:\${tokens}\b|\b{tokens}/USDT\b)", title))
        macro = row["source"] in {"fed", "ecb", "boe", "boj", "bea", "bls"} and row["family"] != "uncatalogued"
        if not (named or macro or row["family"] in {"sanctions", "financial_stability", "geopolitics"}):
            continue
        impact = "risk" if RISK.search(title) or row["family"] in {"sanctions", "financial_stability"} else "event"
        findings.append((row["id"], row["revision"], row["family"], impact))
    return sorted(set(findings))


def decision(idea: Idea, feed: Context, news, gate: str, *, now: float, fee: float) -> str:
    if (feed.symbol != idea.symbol or not idea.known_at <= feed.observed_at <= now < idea.known_at + STEP
            or now - feed.observed_at > DEFAULT_QUOTE_MAX_AGE):
        return "stale"
    if gate == "suspended":
        return "suspended"
    if any(item[-1] == "risk" for item in news):
        return "news_risk"
    if (feed.ask is None or feed.bid is None or not idea.stop < feed.bid <= feed.ask < idea.tp1
            or (feed.ask - feed.bid) / feed.ask > 0.003 or abs(feed.ask / idea.price - 1) > 0.004):
        return "price"
    target = (idea.tp1 + idea.tp2) / 2
    if (target + idea.stop) * (1 - fee - SLIPPAGE) < 2 * feed.ask * (1 + fee + SLIPPAGE):
        return "cost"
    if feed.liquidations_usdt is not None and feed.liquidations_usdt >= idea.volume_usdt * 0.1:
        return "liquidation_risk"
    if feed.oi_change is not None and abs(feed.oi_change) > 0.05:
        return "leverage_shock"
    if feed.imbalance is None or feed.buy_share is None or feed.lead is None:
        return "incomplete"
    if not (0.10 <= feed.imbalance <= 1 and 0.55 <= feed.buy_share <= 1 and -0.001 <= feed.lead <= 0.003):
        return "unconfirmed"
    # A release is not directional evidence. Demand additional buyer pressure in its presence.
    if news and feed.buy_share < 0.65:
        return "event_uncertainty"
    if feed.oi_change is None or feed.liquidations_usdt is None:
        return "partial_observation"
    return "shadow_confirmed" if gate == "positive_sample" else "learning"


def closed_series(frame, end):
    if frame is None or len(frame) < HISTORY:
        return []
    # All venues provide base size, so close * volume is a turnover approximation.
    bars = [Candle(int(row.ts.timestamp()), row.high, row.low, row.close, row.close * row.volume)
            for row in frame.tail(HISTORY).itertuples()]
    return bars if bars[-1].start == end - STEP else []


class EarlyMonitor:
    def __init__(self, connect):
        self.connect = connect
        with closing(connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS early_observations (
                model TEXT, symbol TEXT, boundary INTEGER, regime TEXT, observed REAL, decision TEXT,
                payload TEXT, entry REAL, fee REAL, settled REAL, net REAL,
                PRIMARY KEY (model, symbol, boundary))""")
            db.execute("CREATE INDEX IF NOT EXISTS early_due ON early_observations(model, settled, observed)")

    def settle(self, books, *, now):
        with closing(self.connect()) as db, db:
            rows = db.execute("""SELECT symbol, boundary, observed, entry, fee FROM early_observations
                WHERE model=? AND settled IS NULL AND entry IS NOT NULL AND observed <= ?""",
                              (STRATEGY, now - HORIZON)).fetchall()
            for symbol, boundary, observed, entry, fee in rows:
                quote = books.get(symbol)
                due = observed + HORIZON
                net = None
                if (quote and quote.exchange == "okx" and quote.symbol == symbol
                        and due <= quote.observed_at <= due + GRACE
                        and 0 <= now - quote.observed_at <= DEFAULT_QUOTE_MAX_AGE
                        and 0 < quote.bid <= quote.ask < math.inf and quote.bid_size > 0):
                    net = quote.bid * (1 - fee) * (1 - SLIPPAGE) / entry - 1
                elif now <= due + GRACE:
                    continue
                # Missing exits are explicit; never substitute a stale mark or zero return.
                db.execute("""UPDATE early_observations SET settled=?,net=?
                    WHERE model=? AND symbol=? AND boundary=? AND settled IS NULL""",
                           (now, net, STRATEGY, symbol, boundary))

    def record(self, idea, feed, events, *, now, fee):
        if not 0 <= fee < 0.05:
            raise ValueError("Invalid fee")
        news = news_context(idea.symbol, events, now=now)
        with closing(self.connect()) as db, db:
            past = db.execute("""SELECT settled,net FROM early_observations
                WHERE model=? AND regime=? AND settled>=? AND settled<? AND net IS NOT NULL""",
                              (STRATEGY, idea.regime, now - 30 * 86400, now)).fetchall()
            gate = history_gate(past, as_of=now)
            reason = decision(idea, feed, news, gate, now=now, fee=fee)
            entry = None
            if (reason != "stale" and feed.ask and feed.bid and 0 < feed.bid <= feed.ask < math.inf
                    and (feed.ask - feed.bid) / feed.ask <= 0.003):
                entry = feed.ask * (1 + SLIPPAGE) * (1 + fee)
            payload = json.dumps({"idea": asdict(idea), "market": asdict(feed), "events": news, "gate": gate},
                                 allow_nan=False)
            db.execute("""INSERT OR IGNORE INTO early_observations
                (model,symbol,boundary,regime,observed,decision,payload,entry,fee) VALUES (?,?,?,?,?,?,?,?,?)""",
                       (STRATEGY, idea.symbol, idea.known_at, idea.regime, now, reason, payload, entry, fee))
        return reason

    async def scan(self, session, frames, symbols, events, *, fee):
        now = time.time()
        end = int(now // STEP) * STEP
        series = {s: closed_series(frame, end) for (s, interval, _), (boundary, frame) in frames.items()
                  if interval == "15m" and boundary == end and s in symbols and s.endswith("/USDT")}
        btc = series.get("BTC/USDT", [])
        candidates = [idea for s, bars in series.items()
                      if (idea := early_candidate(s, bars, btc, as_of=end)) is not None]
        with closing(self.connect()) as db:
            previous = {s for (s,) in db.execute("""SELECT symbol FROM early_observations
                WHERE model=? AND boundary>?""", (STRATEGY, end - HORIZON))}
        candidates = [c for c in candidates if c.symbol not in previous]
        candidates.sort(key=lambda c: (-c.rank, c.symbol))
        status = []
        for idea in candidates[:2]:
            context = await collect_context(session, idea.symbol)
            status.append(self.record(idea, context, events, now=time.time(), fee=fee))
        return {"checked": len(series), "new": len(candidates), "observations": status}

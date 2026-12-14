"""Experimental spot continuation setups based on closed candles and nearby levels."""

import math

import pandas as pd

from strategies import candidate_setups, is_bullish

CONTINUATION = "continuation_v2"
CONFIRMED_CONTINUATION = "continuation_v3"
MINUTE_CONFIRMED_CONTINUATION = "continuation_v4"
MINUTE_CONFIRMATION_SECONDS = 120


def continuation_candidate(
    symbol: str, five: pd.DataFrame, fifteen: pd.DataFrame, btc_fifteen: pd.DataFrame,
) -> dict | None:
    """Find a confirmed pullback or a measured-range breakout under a supportive BTC trend."""
    if min(len(five), len(fifteen), len(btc_fifteen)) < 30:
        return None
    local_closes, btc_closes = fifteen["close"], btc_fifteen["close"]
    if not fifteen["ts"].tail(5).reset_index(drop=True).equals(
        btc_fifteen["ts"].tail(5).reset_index(drop=True),
    ) or not (is_bullish(btc_closes) and is_bullish(local_closes)):
        return None
    if local_closes.iloc[-5] <= 0 or btc_closes.iloc[-5] <= 0:
        return None
    relative_return = float(local_closes.iloc[-1] / local_closes.iloc[-5]
                            - btc_closes.iloc[-1] / btc_closes.iloc[-5])
    if not math.isfinite(relative_return) or (symbol.split("/", 1)[0] != "BTC" and relative_return <= 0):
        return None

    last, previous = five.iloc[-1], five.iloc[-2]
    if last["close"] <= max(last["open"], previous["close"]):
        return None
    patterns = {row["strategy"]: row for row in candidate_setups(symbol, five, fifteen, True)}
    if not patterns:
        return None
    history = five.iloc[-21:-1]
    ceiling = float(history["high"].max())
    floor = float(history["low"].min())
    if patterns["breakout_v1"]["eligible"]:
        seed = patterns["breakout_v1"]
        height = ceiling - floor
        stop = min(seed["reference"] - seed["atr"] / 2, ceiling - seed["atr"] / 4)
        tp1, tp2 = ceiling + height / 2, ceiling + height
        kind, level = "breakout", ceiling
    elif patterns["pullback_v1"]["eligible"]:
        seed = patterns["pullback_v1"]
        stop = min(float(last["low"]), float(previous["low"])) - seed["atr"] / 4
        tp1, tp2 = ceiling, ceiling + seed["atr"]
        kind = "pullback"
        level = float(five["close"].ewm(span=9, adjust=False).mean().iloc[-1])
    else:
        return None
    if not all(map(math.isfinite, (stop, tp1, tp2))) or not 0 < stop < seed["reference"] < tp1 < tp2:
        return None

    return {**seed, "strategy": CONTINUATION, "stop": stop, "tp1": tp1, "tp2": tp2,
            "pattern": kind, "pattern_level": level, "relative_return_pct": 100 * relative_return}

def confirmed_continuation_candidate(
    symbol: str, five: pd.DataFrame, fifteen: pd.DataFrame, btc_fifteen: pd.DataFrame, *, history_length: int,
) -> dict | None:
    """Wait for the immediately following closed 5m candle to stay above setup support."""
    if len(five) <= history_length:
        return None
    confirmation = five.iloc[-1]
    setup_close = confirmation["ts"]
    if five["ts"].iloc[-2] + pd.Timedelta(minutes=5) != setup_close:
        return None
    source_fifteen = fifteen.loc[fifteen["ts"] + pd.Timedelta(minutes=15) <= setup_close].tail(history_length)
    source_btc = btc_fifteen.loc[btc_fifteen["ts"] + pd.Timedelta(minutes=15) <= setup_close].tail(history_length)
    if min(len(source_btc), len(source_fifteen)) < history_length:
        return None
    previous = continuation_candidate(symbol, five.iloc[:-1].tail(history_length), source_fifteen, source_btc)
    if previous is None or not (is_bullish(fifteen["close"].tail(history_length))
                                and is_bullish(btc_fifteen["close"].tail(history_length))):
        return None
    support = previous["pattern_level"]
    if not (math.isfinite(support) and 0 < support <= confirmation["low"]
            and support < confirmation["close"] < previous["tp1"]):
        return None
    return {**previous, "strategy": CONFIRMED_CONTINUATION, "confirmation_level": support,
            "confirmed_candle": confirmation["ts"].isoformat()}


def confirm_minute_continuation(
    setup: dict, minute_bars: pd.DataFrame, *, as_of: float,
) -> tuple[dict | None, str]:
    """Require consecutive closed minutes above support in the original 5m window."""
    origin = setup["snapshot_5m_close"]
    if not 0 <= as_of - origin < 300:
        return None, "Исходная 5-минутная свеча устарела"
    if as_of - origin < MINUTE_CONFIRMATION_SECONDS:
        return None, "Ожидаются две закрытые минутные свечи после исходного движения"

    boundary = int(as_of // 60) * 60
    first = pd.Timestamp(origin, unit="s", tz="UTC")
    last = pd.Timestamp(boundary, unit="s", tz="UTC")
    expected = pd.date_range(start=first, end=last, freq="1min", inclusive="left")
    observed = minute_bars.loc[(minute_bars["ts"] >= first) & (minute_bars["ts"] < last)].sort_values("ts")
    if observed["ts"].tolist() != expected.tolist():
        return None, "Не хватает последовательных закрытых минутных свечей"
    support = setup["pattern_level"]
    if not (math.isfinite(support) and support > 0 and (observed["low"] >= support).all()
            and (observed["close"] > support).all() and (observed["volume"] > 0).all()):
        return None, "Минутные свечи не подтвердили удержание уровня"
    if (observed["close"] >= setup["tp1"]).any():
        return None, "Минутное закрытие уже достигло первой цели"

    return {**setup, "strategy": MINUTE_CONFIRMED_CONTINUATION,
            "confirmation_level": support, "confirmed_at": boundary}, ""

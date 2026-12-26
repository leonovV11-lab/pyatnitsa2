"""Offline only. Matched price reactions are descriptive, not trade returns or causal effects."""

import math
from statistics import median

from news_journal import headline_assets
from official_news import SOURCES, _article_url

_FEEDS = {s.slug: s for s in SOURCES}
_STEP = 300
_HORIZON = 3 * _STEP


def _move(bars, start):
    rows = [bars[t] for t in range(start, start + _HORIZON, _STEP)]
    if not all(math.isfinite(x) and x > 0 for opening, close in rows for x in (opening, close)):
        raise ValueError("Invalid price")
    result = (rows[-1][1] / rows[0][0] - 1) * 100
    if not math.isfinite(result):
        raise ValueError("Invalid move")
    return result


def compare_mention(event, symbol, *, venue, candles, peers, as_of, observed, other_events, prediction=None):
    """Compare one verified journal revision with a fixed same-quote basket.

    The caller must supply a preselected basket and one venue's historical 5m bars
    as {symbol: {UTC opening second: (open, close)}}. 'observed' comprises proven
    continuous feed coverage intervals. 'other_events' covers every other release
    or revision in that archive. Never infer absence of news across gaps.
    """
    source = _FEEDS.get(event["source"])
    known = event["known_at"]
    if (source is None or not event["url"] or _article_url(event["url"], source) != event["url"]
            or not all(t is not None and math.isfinite(t) and 0 < t <= known
                       for t in (known, event["published_at"], event["fetched_at"], event.get("verified_at")))
            or not math.isfinite(as_of) or not venue):
        raise ValueError("Missing or invalid first-party journal clocks or source")
    mentioned = set(headline_assets(event["title"]))
    base, _, quote = symbol.partition("/")
    peers = tuple(peers)
    if (not quote or "/" in quote or base not in mentioned or quote in mentioned
            or len(peers) < 3 or len(set(peers)) != len(peers)
            or any(not s.partition("/")[0] or s.partition("/")[0] in mentioned
                   or s.partition("/")[2] != quote for s in peers)):
        raise ValueError("Expected a direct mention and at least three distinct unaffected base symbols")
    start = math.ceil(known / _STEP) * _STEP
    control = start - 86400
    identity = {"event_id": event["id"], "revision": event["revision"], "venue": venue, "symbol": symbol}
    if prediction is not None and (
        any(prediction.get(k) != v for k, v in identity.items()) or prediction.get("direction") not in {"up", "down"}
        or not known <= prediction["made_at"] < start
    ):
        raise ValueError("Prediction not matched to the release before the first full candle")
    row = {**identity, "known_at": known, "source": source.slug, "peers": peers, "control_open": control,
           "first_post_event_open": start, "as_of": as_of, "prediction": prediction, "observed": None}
    if start + _HORIZON > as_of:
        return {**row, "reason": "horizon_not_closed"}
    windows = ((control - _STEP, control + _HORIZON), (start - _STEP, start + _HORIZON))
    intervals = tuple(observed)
    if not all(any(lo <= a and hi >= b for lo, hi in intervals) for a, b in windows):
        return {**row, "reason": "coverage_gap"}
    if any(a <= other["known_at"] < b for other in other_events for a, b in windows):
        return {**row, "reason": "overlap"}
    try:
        # A missing peer invalidates the comparison. Never reselect after seeing outcomes.
        basket = median(_move(candles[s], start) for s in peers)
        prior_basket = median(_move(candles[s], control) for s in peers)
        move = _move(candles[symbol], start)
        prior = _move(candles[symbol], control)
    except (KeyError, TypeError, ValueError, OverflowError):
        return {**row, "reason": "incomplete_bars"}
    direction = "up" if move > 0 else "down" if move < 0 else "flat"
    row["observed"] = {
        "return_pct": move, "peer_median_pct": basket, "excess_pp": move - basket,
        "control_return_pct": prior, "control_peer_median_pct": prior_basket,
        "difference_in_differences_pp": (move - basket) - (prior - prior_basket),
        "direction": direction, "direction_correct": prediction["direction"] == direction if prediction else None,
    }
    return row

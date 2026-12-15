"""Offline research review. Does not connect to markets or deliver trade signals."""
from dataclasses import dataclass
from math import isfinite

CHECKS = (
    "technical", "volume", "trade_flow", "liquidity", "volatility", "derivatives",
    "cross_market", "fundamentals", "sector", "macro", "news", "sentiment",
    "onchain", "flows_seasonality", "quantitative", "regime", "validation",
    "execution", "portfolio", "post_entry",
)
# These are distinct kinds of information, not twenty statistical votes.
FAMILIES = {
    "technical": "price", "volume": "price", "volatility": "price",
    "trade_flow": "market_activity", "derivatives": "market_activity",
    "cross_market": "market_context", "macro": "market_context",
    "fundamentals": "fundamentals", "sector": "fundamentals",
    "onchain": "network_activity", "flows_seasonality": "network_activity",
    "sentiment": "attention",
}
REQUIRED = frozenset(("liquidity", "news", "validation", "execution", "portfolio"))
VALID = frozenset(("supports", "neutral", "opposes", "block"))
# Examples only. Feed owners must calibrate these to the market and horizon.
AGE_LIMIT = {"trade_flow": 60, "liquidity": 30, "execution": 30,
             "portfolio": 60, "news": 900, "validation": 86400}
DEFAULT_AGE = 86400


@dataclass(frozen=True)
class Evidence:
    check: str
    verdict: str
    lineage: str
    observed_at: float
    known_at: float
    primary: bool = False


def assess(evidence, *, as_of, asset_kind="crypto", post_entry=False):
    """One timestamp and one asset per invocation. 'primary' is trusted metadata."""
    if not isfinite(as_of) or asset_kind not in {"crypto", "equity"}:
        raise ValueError("Invalid as-of or asset kind")
    not_applicable = set()
    if asset_kind == "equity":
        not_applicable.add("onchain")
    directional_families = set(FAMILIES.values())
    if not post_entry:
        not_applicable.add("post_entry")
    bucket = {check: set() for check in CHECKS}
    for item in evidence:
        if item.check not in bucket or item.verdict not in VALID or not item.lineage.strip():
            raise ValueError("Invalid evidence")
        if item.check in not_applicable or (item.check == "news" and not item.primary):
            continue
        if not (isfinite(item.observed_at) and isfinite(item.known_at)
                and 0 <= item.observed_at <= item.known_at <= as_of
                and as_of - item.observed_at <= AGE_LIMIT.get(item.check, DEFAULT_AGE)):
            continue
        bucket[item.check].add((item.verdict, item.lineage))

    checks = {}
    supports = {family: set() for family in directional_families}
    opposing = set()
    excluded = set()
    for check, values in bucket.items():
        verdicts = {verdict for verdict, _ in values}
        if check in not_applicable:
            state = "not_applicable"
        elif not verdicts:
            state = "unknown"
        elif "block" in verdicts:
            state = "block"
        elif "opposes" in verdicts and "supports" in verdicts:
            state = "conflict"
        elif "opposes" in verdicts:
            state = "opposes"
        elif "supports" in verdicts:
            state = "supports"
        else:
            state = "neutral"
        checks[check] = state
        family = FAMILIES.get(check)
        if family and state == "supports":
            supports[family].update(lineage for v, lineage in values if v == "supports")
        if family and state in {"opposes", "conflict", "block"}:
            opposing.add(family)
        if state == "block" or (check in REQUIRED and state in {"opposes", "conflict"}):
            excluded.add(check)

    # Count distinct lineages and distinct families, maximum matching. RSI
    # and MACD from the same candles cannot manufacture an extra confirmation.
    matched = {}
    def match(family, seen):
        for lineage in sorted(supports[family]):
            if lineage in seen:
                continue
            seen.add(lineage)
            if lineage not in matched or match(matched[lineage], seen):
                matched[lineage] = family
                return True
        return False

    count = sum(match(family, set()) for family in sorted(directional_families))
    # No positive validation/operational clearance can be inferred from neutral.
    mandatory = {"liquidity", "validation", "execution", "portfolio"}
    missing = {key for key in REQUIRED if checks[key] == "unknown"}
    not_cleared = {key for key in mandatory if checks[key] == "neutral"}
    if excluded:
        result = "blocked"
    elif missing or not_cleared:
        result = "insufficient_data"
    elif opposing or count < 2:
        result = "watch_only"
    else:
        result = "paper_candidate_not_prediction"
    return {"result": result, "checks": checks, "distinct_support_groups": count,
            "vetoes": sorted(excluded), "missing_required": sorted(missing | not_cleared),
            "opposing_groups": sorted(opposing)}

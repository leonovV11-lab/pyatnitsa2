"""Shared weekly performance threshold. It must never control risk or trade size."""
from decimal import Decimal

WEEKLY_PROFIT_TARGET = Decimal("0.05")
WEEKLY_CONTINUATION_PERCENT = int(WEEKLY_PROFIT_TARGET * 100)
# A previously used percentage must not revive a button from an older prompt format.
WEEKLY_PROMPT_TAG = f"{WEEKLY_CONTINUATION_PERCENT}:v2"

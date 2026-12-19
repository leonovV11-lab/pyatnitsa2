"""Shared weekly performance threshold. It must never control risk or trade size."""
from decimal import Decimal

WEEKLY_PROFIT_TARGET = Decimal("0.10")
WEEKLY_CONTINUATION_PERCENT = int(WEEKLY_PROFIT_TARGET * 100)

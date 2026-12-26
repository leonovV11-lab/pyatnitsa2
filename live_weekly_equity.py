"""Calculate one account's weekly equity from an offline JSON file.

Run python live_weekly_equity.py week.json. Use an opaque scope, distinct for
each account and venue. Times are Unix seconds. Snapshots are immediately
BEFORE events at their timestamps, so flows cover [start, end). Start is
Monday 00:00 MSK and end can be earlier than the following Monday.

Example without transfers (see tests/test_live_weekly_equity.py for all rows):
{
  "scope": "demo", "account_type": "virtual", "start": 1798405200, "end": 1799010000,
  "opening": {"scope": "demo", "account_type": "virtual", "at": 1798405200,
              "complete": true, "gross_assets_usdt": "100", "liabilities_usdt": "0"},
  "closing": {"scope": "demo", "account_type": "virtual", "at": 1799010000,
              "complete": true, "gross_assets_usdt": "110", "liabilities_usdt": "2"},
  "external_flows": {"scope": "demo", "account_type": "virtual", "complete": true,
                     "start": 1798405200, "end": 1799010000, "items": []}
}

Use "actual" or "virtual". A complete snapshot prices all assets (including
locked funds and open positions) once in USDT, before subtracting all debt,
interest and other liabilities. Never substitute free balance or session budget.
Flow items have id, at, kind (deposit or withdrawal) and positive amount_usdt
at transfer time. Exclude internal transfers. Fees remain in account performance.
Optional linked_pnl and model_pnl use the external_flows header with net_usdt
instead of items. Each comparison is for the same account scope and interval.
Unknown fields are rejected. Mark completeness separately on each section.
Completeness is declared by the file producer and cannot be checked externally.
"""

import argparse
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Context, Decimal, InvalidOperation, localcontext
from pathlib import Path

from live_session import moscow_week_start

_WEEK = 7 * 86400
_MSK = timezone(timedelta(hours=3))
_LAST_MSK_SECOND = datetime.max.replace(tzinfo=_MSK, microsecond=0).timestamp()
_FIELDS = {"scope", "account_type", "start", "end", "opening", "closing", "external_flows",
           "linked_pnl", "model_pnl"}


@dataclass(frozen=True)
class CapitalChange:
    opening_usdt: Decimal
    closing_usdt: Decimal
    deposits_usdt: Decimal
    withdrawals_usdt: Decimal
    change_usdt: Decimal
    percent_of_opening: Decimal | None


@dataclass(frozen=True)
class WeeklyEquity:
    account_type: str
    start: int
    end: int
    capital: CapitalChange | None
    capital_problem: str | None
    linked_pnl_usdt: Decimal | None
    model_pnl_usdt: Decimal | None
    difference_usdt: Decimal | None


def _amount(value, *, signed=False) -> Decimal:
    if isinstance(value, Decimal):
        exponent = value.as_tuple().exponent
        if not isinstance(exponent, int) or exponent < -24 or value.adjusted() >= 20:
            raise ValueError("Invalid amount")
    elif type(value) not in (int, str) or not re.fullmatch(r"-?[0-9]{1,20}(?:\.[0-9]{1,24})?", str(value)):
        raise ValueError("Expected a fixed-point USDT amount")
    result = Decimal(value)
    if not signed and result < 0:
        raise ValueError("Expected a nonnegative amount")
    return result


def _complete(row, expected, *fields) -> bool:
    return (isinstance(row, Mapping) and row.keys() == {*expected, *fields, "complete"}
            and row["complete"] is True
            and all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items()))


def _snapshot(row, source, at: int, label: str) -> Decimal:
    if _complete(row, dict(source, at=at), "gross_assets_usdt", "liabilities_usdt"):
        try:
            return _amount(row["gross_assets_usdt"]) - _amount(row["liabilities_usdt"])
        except ValueError:
            pass
    raise ValueError(f"проверьте {label} снимок, включая активы и обязательства")


def _transfers(row, interval) -> tuple[Decimal, Decimal]:
    if not _complete(row, interval, "items") or not isinstance(row["items"], list):
        raise ValueError("нужна полная история вводов и выводов за период")
    seen = set()
    deposits = withdrawals = Decimal(0)
    for item in row["items"]:
        if not isinstance(item, Mapping) or item.keys() != {"id", "kind", "at", "amount_usdt"}:
            raise ValueError("неверные поля внешнего перевода")
        key, at = item["id"], item["at"]
        if not isinstance(key, str) or not key or key.strip() != key or key in seen:
            raise ValueError("нет уникального идентификатора перевода")
        seen.add(key)
        if type(at) is not int or not interval["start"] <= at < interval["end"]:
            raise ValueError("перевод за пределами периода")
        try:
            amount = _amount(item["amount_usdt"])
        except ValueError:
            raise ValueError("неверная сумма перевода") from None
        if not amount or item["kind"] not in ("deposit", "withdrawal"):
            raise ValueError("проверьте вид и сумму внешнего перевода")
        if item["kind"] == "deposit":
            deposits += amount
        else:
            withdrawals += amount
    return deposits, withdrawals


def _comparison(row, interval) -> Decimal | None:
    if _complete(row, interval, "net_usdt"):
        try:
            return _amount(row["net_usdt"], signed=True)
        except ValueError:
            pass
    return None


def calculate_weekly_equity(history: Mapping) -> WeeklyEquity:
    """Keep account change and comparison rows independent, even if evidence is missing."""
    if not isinstance(history, Mapping) or history.keys() - _FIELDS:
        raise ValueError("Проверьте поля объекта JSON")
    scope, kind = history.get("scope"), history.get("account_type")
    if not isinstance(scope, str) or not scope or scope.strip() != scope or kind not in ("actual", "virtual"):
        raise ValueError("Проверьте тип и обозначение счёта")
    start, end = history.get("start"), history.get("end")
    if (type(start) is not int or type(end) is not int or not 0 <= start < end <= start + _WEEK
            or end > _LAST_MSK_SECOND or moscow_week_start(start) != start):
        raise ValueError("Проверьте границы недели по Москве")

    source = {"scope": scope, "account_type": kind}
    interval = dict(source, start=start, end=end)
    linked = _comparison(history.get("linked_pnl"), interval)
    model = _comparison(history.get("model_pnl"), interval)
    with localcontext(Context(prec=64)):
        try:
            opening = _snapshot(history.get("opening"), source, start, "начальный")
            closing = _snapshot(history.get("closing"), source, end, "конечный")
            deposits, withdrawals = _transfers(history.get("external_flows"), interval)
        except ValueError as exc:
            return WeeklyEquity(kind, start, end, None, str(exc), linked, model, None)
        change = closing - opening - deposits + withdrawals
        # This ratio is not a time-weighted return when cash moves during the week.
        percent = change * 100 / opening if opening > 0 else None
        capital = CapitalChange(opening, closing, deposits, withdrawals, change, percent)
        difference = change - linked if linked is not None else None
        return WeeklyEquity(kind, start, end, capital, None, linked, model, difference)


def format_weekly_equity(report: WeeklyEquity) -> str:
    """Render supplied data only. Never certify a target or expose the account scope."""
    def stamp(at):
        return datetime.fromtimestamp(at, _MSK).strftime("%d.%m.%Y %H:%M:%S")

    def money(value):
        return f"{value:+f} USDT" if value is not None else "нет полных данных"

    kind = "виртуальный" if report.account_type == "virtual" else "фактический"
    period = "неделя" if report.end - report.start == _WEEK else "часть недели"
    lines = [f"По данным файла, {kind} счёт, {period}",
             f"[{stamp(report.start)}, {stamp(report.end)}) МСК"]
    capital = report.capital
    if capital is None:
        lines.append(f"Динамика капитала недоступна — {report.capital_problem}.")
    else:
        lines.append(f"Капитал за вычетом обязательств {capital.opening_usdt:f} → {capital.closing_usdt:f} USDT")
        lines.append(f"Вводы {capital.deposits_usdt:f} USDT, выводы {capital.withdrawals_usdt:f} USDT")
        ratio = capital.percent_of_opening
        suffix = f" ({ratio:+.4f}% от начального капитала)" if ratio is not None else ""
        lines.append(f"Изменение без вводов и выводов {money(capital.change_usdt)}{suffix}")
    lines.append(f"PnL привязанных сделок — {money(report.linked_pnl_usdt)}")
    if report.difference_usdt is not None:
        lines.append(f"Изменение капитала минус PnL привязанных сделок — {money(report.difference_usdt)}")
    lines.append(f"PnL модели — {money(report.model_pnl_usdt)}")
    return "\n".join(lines)


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


def _invalid_constant(value):
    raise ValueError("Invalid JSON number")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("history", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.history.drive.startswith("\\\\"):
            raise ValueError("Local file required")
        data = json.loads(args.history.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys,
                          parse_constant=_invalid_constant, parse_float=Decimal)
        report = calculate_weekly_equity(data)
    except (OSError, ValueError, InvalidOperation, RecursionError):
        print("Не удалось прочитать историю. Проверьте локальный JSON, счёт и границы недели.", file=sys.stderr)
        return 2
    print(format_weekly_equity(report))
    return 0 if report.capital is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())

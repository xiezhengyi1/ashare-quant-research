"""Collect unadjusted BaoStock panels for an explicitly bounded date window."""
import csv
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import baostock as bs

from ..round14.peer.fetch_baostock import DAY_FIELDS, MIN_FIELDS, fetch

FIELDS = (
    "date", "open", "high", "low", "close", "prev_close", "limit_up", "limit_down",
    "tradable", "confirm", "fill", "volume", "share_multiplier", "cash_dividend_per_share",
)
CENT = Decimal("0.01")


def prices(code, fields, first, last, frequency):
    return fetch(bs.query_history_k_data_plus(
        f"sz.{code}", fields, start_date=first, end_date=last, frequency=frequency, adjustflag="3",
    ))[1]


def save(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect(output, calendar, first, last, minute_first, code):
    daily = prices(code, DAY_FIELDS, first, last, "d")
    assert [row["date"] for row in daily] == calendar, code
    cash = defaultdict(Decimal)
    shares = defaultdict(Decimal)
    adjustments = []
    for year in range(int(first[:4]), int(last[:4]) + 1):
        dividend_fields, dividends = fetch(bs.query_dividend_data(
            f"sz.{code}", year=str(year), yearType="operate",
        ))
        for event in dividends:
            ex_date = event["dividOperateDate"]
            if not first <= ex_date <= last:
                continue
            adjustments.append(event)
            amount = Decimal(event["dividCashPsBeforeTax"] or "0")
            ratio = Decimal(event["dividStocksPs"] or "0") + Decimal(event["dividReserveToStockPs"] or "0")
            if amount:
                cash[event["dividPayDate"]] += amount
                assert event["dividPayDate"] == ex_date, event
            if ratio:
                shares[event["dividStockMarketDate"]] += ratio
                assert event["dividStockMarketDate"] == ex_date, event

    minutes = {}
    trading_dates = [row["date"] for row in daily if row["date"] >= minute_first and row["tradestatus"] == "1"]
    for index in range(0, len(trading_dates), 30):
        span = trading_dates[index:index + 30]
        for bar in prices(code, MIN_FIELDS, span[0], span[-1], "5"):
            clock = bar["time"][8:12]
            if clock in {"1000", "1010"}:
                key = (bar["date"], clock)
                assert key not in minutes, (code, key)
                minutes[key] = bar
    assert len(minutes) == 2 * len(trading_dates), (code, len(minutes), len(trading_dates))

    panel = []
    for row in daily:
        date = row["date"]
        is_trading = row["tradestatus"] == "1"
        assert row["adjustflag"] == "3" and row["isST"] in {"0", "1"}, row
        prior = Decimal(row["preclose"])
        band = Decimal("0.05" if row["isST"] == "1" else "0.10")
        limit_up = (prior * (1 + band)).quantize(CENT, rounding=ROUND_HALF_UP)
        limit_down = (prior * (1 - band)).quantize(CENT, rounding=ROUND_HALF_UP)
        confirm = fill = volume = ""
        if date >= minute_first and is_trading:
            confirm = minutes[date, "1000"]["close"]
            bar = minutes[date, "1010"]
            fill, volume = bar["open"], bar["volume"]
            assert all(Decimal(row["low"]) <= Decimal(price) <= Decimal(row["high"])
                       for price in (confirm, fill)), (code, date, confirm, fill)
            assert 0 < int(volume) <= int(row["volume"]), (code, date, volume)
        panel.append(dict(
            date=date, open=row["open"], high=row["high"], low=row["low"], close=row["close"],
            prev_close=row["preclose"], limit_up=limit_up, limit_down=limit_down,
            tradable=int(is_trading), confirm=confirm, fill=fill, volume=volume,
            share_multiplier=1 + shares[date], cash_dividend_per_share=cash[date],
        ))
    save(output / f"{code}.csv", FIELDS, panel)
    save(output / "source" / f"{code}_daily.csv", daily[0].keys(), daily)
    save(output / "source" / f"{code}_dividends.csv", dividend_fields, adjustments)
    print(code, len(panel), len(trading_dates), len(adjustments), flush=True)


def main(directory, first, last, minute_first, *codes):
    output = Path(directory)
    (output / "source").mkdir(parents=True, exist_ok=True)
    login = bs.login()
    assert login.error_code == "0", login.error_msg
    calendar_fields, calendar_rows = fetch(bs.query_trade_dates(first, last))
    save(output / "source" / "calendar.csv", calendar_fields, calendar_rows)
    calendar = [row["calendar_date"] for row in calendar_rows if row["is_trading_day"] == "1"]
    for code in codes:
        collect(output, calendar, first, last, minute_first, code)
    bs.logout()


if __name__ == "__main__":
    main(*sys.argv[1:])

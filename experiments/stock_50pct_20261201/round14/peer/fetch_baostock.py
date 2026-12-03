"""Fetch the frozen 2023-12 through 2025-12 BaoStock training panel."""
import csv
import sys
from pathlib import Path

import baostock as bs

HERE = Path(__file__).resolve().parent
CODES = ("000063", "000725", "002281")
FIRST, LAST = "2023-12-01", "2025-12-31"
MIN_FIELDS = "date,time,code,open,high,low,close,volume,amount,adjustflag"
DAY_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,adjustflag,tradestatus,pctChg,isST"
DIVIDEND_YEARS = ("2024", "2025")


def write_rows(name, fields, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fetch(result):
    assert result.error_code == "0", result.error_msg
    rows = []
    while result.next():
        rows.append(dict(zip(result.fields, result.get_row_data(), strict=True)))
    assert result.error_code == "0", result.error_msg
    return result.fields, rows


def main(mode, code, year):
    login = bs.login()
    assert login.error_code == "0", login.error_msg
    if mode == "daily":
        fields, calendar = fetch(bs.query_trade_dates(FIRST, LAST))
        write_rows("calendar.csv", fields, calendar)
        all_rows = []
        all_dividends = []
        for ticker in CODES:
            fields, rows = fetch(bs.query_history_k_data_plus(
                f"sz.{ticker}", DAY_FIELDS, start_date=FIRST, end_date=LAST,
                frequency="d", adjustflag="3"))
            for row in rows:
                row["code"] = ticker
                row["prev_close"] = row.pop("preclose")
            all_rows.extend(rows)
            for dividend_year in DIVIDEND_YEARS:
                dividend_fields, dividends = fetch(bs.query_dividend_data(
                    f"sz.{ticker}", year=dividend_year, yearType="operate"))
                all_dividends.extend(
                    row for row in dividends if FIRST <= row["dividOperateDate"] <= LAST)
        write_rows("daily.csv", [("prev_close" if x == "preclose" else x) for x in fields], all_rows)
        write_rows("dividends.csv", dividend_fields, all_dividends)
    if mode == "minute":
        fields, rows = fetch(bs.query_history_k_data_plus(
            f"sz.{code}", MIN_FIELDS, start_date=f"{year}-01-01", end_date=f"{year}-12-31",
            frequency="5", adjustflag="3"))
        assert rows, (code, year)
        write_rows(f"minute_baostock_sz.{code}_{year}.csv", fields, rows)
        print(code, year, len(rows), flush=True)
    bs.logout()


if __name__ == "__main__":
    main(*sys.argv[1:])

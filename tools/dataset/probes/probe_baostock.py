# -*- coding: utf-8 -*-
"""测试 baostock 可用性与 PIT 指数成分接口。"""
import io
import sys

import baostock as bs

lg = bs.login()
print("login:", lg.error_code, lg.error_msg)

# 1) 交易日历
rs = bs.query_trade_dates(start_date="2026-09-20", end_date="2026-10-05")
print("\n[贸易日] error:", rs.error_code)
while rs.error_code == "0" and rs.next():
    print("   ", rs.get_row_data())

# 2) HS300 成分（PIT）
for d in ["2017-01-03", "2020-09-25", "2026-09-29"]:
    rs = bs.query_hs300_stocks(date=d)
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    print(f"\n[hs300 {d}] n={len(rows)} fields={rs.fields if hasattr(rs,'fields') else '?'} sample={rows[:3]}")

# 3) ZZ500 成分
for d in ["2026-09-29"]:
    rs = bs.query_zz500_stocks(date=d)
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    print(f"\n[zz500 {d}] n={len(rows)} sample={rows[:3]}")

# 4) 个股日线（不复权 adjustflag=3 / 后复权=1）
rs = bs.query_history_k_data_plus(
    "sh.600000",
    "date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,pctChg",
    start_date="2026-09-20", end_date="2026-09-30", frequency="d", adjustflag="3")
rows = []
while rs.error_code == "0" and rs.next():
    rows.append(rs.get_row_data())
print(f"\n[daily sh.600000 不复权] n={len(rows)}")
for r in rows:
    print("   ", r)

rs = bs.query_history_k_data_plus(
    "sh.600000", "date,close,volume,adjustflag",
    start_date="2026-09-20", end_date="2026-09-30", frequency="d", adjustflag="1")
rows = []
while rs.error_code == "0" and rs.next():
    rows.append(rs.get_row_data())
print(f"\n[daily sh.600000 后复权] n={len(rows)}")
for r in rows:
    print("   ", r)

# 5) 退市股是否可得？(sh.600005 武钢股份 2016-06 退市)
for code in ["sh.600005", "sz.000003", "sh.600001"]:
    rs = bs.query_history_k_data_plus(code, "date,close", start_date="2000-01-01", end_date="2026-09-30",
                                      frequency="d", adjustflag="3")
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    print(f"\n[退市股 {code}] n={len(rows)} err={rs.error_code} {rs.error_msg}"
          + (f" first={rows[0]} last={rows[-1]}" if rows else ""))

bs.logout()
print("\nDONE")

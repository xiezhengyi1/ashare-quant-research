# -*- coding: utf-8 -*-
"""探测 baostock 指数成分接口的最早可用日期（决定重建文件的覆盖起点）。"""
import time
import baostock as bs

bs.login()
probe = ["2004-01-02", "2004-06-30", "2005-01-04", "2005-04-08", "2005-06-30", "2005-12-30",
         "2006-01-04", "2006-06-30", "2007-01-04", "2007-06-29", "2008-01-02", "2009-01-05",
         "2010-01-04", "2011-01-04", "2013-01-04", "2015-01-05", "2016-01-04", "2017-01-03",
         "2020-09-25", "2026-09-29"]
for fn in ["query_hs300_stocks", "query_zz500_stocks"]:
    print(f"\n=== {fn} ===")
    for d in probe:
        try:
            rs = getattr(bs, fn)(date=d)
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            upd = rows[0][0] if rows else "-"
            print(f"  {d}: n={len(rows):4d} update_date={upd}")
        except Exception as e:  # noqa: BLE001
            print(f"  {d}: EXC {type(e).__name__} {e}")
        time.sleep(0.05)
bs.logout()

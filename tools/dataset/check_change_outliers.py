# -*- coding: utf-8 -*-
"""核查 C 部分 5 个 e_change 异常点：确认 $change 与 $close 的内部一致性，
并判断差异来自本数据集还是 baostock 的 pctChg 口径。"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")

import qlib
from qlib.constant import REG_CN
from qlib.data import D
import baostock as bs

qlib.init(provider_uri=QLIB_DIR, region=REG_CN, expression_cache=None, dataset_cache=None,
          logging_level="ERROR")

CASES = [("SZ301156", "2023-06-28", "2023-07-06"),
         ("SZ301206", "2025-06-02", "2025-06-10"),
         ("SZ002448", "2024-06-06", "2024-06-14"),
         ("SH688231", "2024-06-25", "2024-07-03"),
         ("SH688097", "2025-10-08", "2025-10-16")]

lg = bs.login()
for code, s, e in CASES:
    df = D.features([code], ["$close", "$factor", "$change", "$volume"], start_time=s,
                    end_time=e).reset_index()
    df["raw_close"] = df["$close"] / df["$factor"]
    # 本数据集内部一致性：$change 是否 == $close.pct_change()
    df["derived_change"] = df["$close"].pct_change()
    rs = bs.query_history_k_data_plus(code[:2].lower() + "." + code[2:],
                                      "date,close,preclose,pctChg,volume",
                                      start_date=s, end_date=e, frequency="d", adjustflag="3")
    brow = {}
    while rs.error_code == "0" and rs.next():
        r = rs.get_row_data()
        brow[r[0]] = r
    print(f"\n=== {code} ===")
    print(f"{'date':12s} {'$close':>10s} {'$factor':>9s} {'raw':>8s} {'$change':>10s} "
          f"{'pct_change':>11s} {'bs_pctChg/100':>14s} {'bs_close':>9s} {'bs_preclose':>11s}")
    for _, r in df.iterrows():
        d = str(r["datetime"])[:10]
        b = brow.get(d, ["", "", "", "", ""])
        print(f"{d:12s} {r['$close']:10.4f} {r['$factor']:9.6f} {r['raw_close']:8.3f} "
              f"{r['$change']:10.5f} {r['derived_change']:11.5f} "
              f"{(float(b[3])/100 if b[3] else float('nan')):14.5f} "
              f"{b[1]:>9s} {b[2]:>11s}")
bs.logout()

# -*- coding: utf-8 -*-
"""P1 验证：cn_data_v2 能被 qlib 正常初始化并读取字段；核对字段口径。"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")

import qlib  # noqa: E402
from qlib.constant import REG_CN  # noqa: E402
from qlib.data import D  # noqa: E402

print("qlib file:", qlib.__file__)
qlib.init(provider_uri=QLIB_DIR, region=REG_CN, expression_cache=None, dataset_cache=None,
          logging_level="WARNING")
print("qlib.init OK ->", QLIB_DIR)

cal = D.calendar(start_time="2020-01-01", end_time="2026-12-31")
print(f"\ncalendar n={len(cal)} first={cal[0]} last={cal[-1]}")
print("最后 5 个交易日:", [str(x.date()) for x in cal[-5:]])

inst_all = D.instruments("all")
print("\ninstruments('all') ->", type(inst_all).__name__, inst_all if isinstance(inst_all, str) else "")

for code in ["SH600000", "SZ000001", "SH600005", "SZ000003", "BJ430017"]:
    try:
        df = D.features([code], ["$open", "$high", "$low", "$close", "$volume", "$factor",
                                 "$change", "$vwap", "$amount"],
                        start_time="2026-09-20", end_time="2026-09-29")
        print(f"\n=== {code} shape={df.shape} ===")
        print(df.to_string())
    except Exception as e:
        print(f"\n=== {code} FAIL {type(e).__name__}: {e}")

print("\n=== SH600000 2020-09-25（与 Lead 给的旧 dump 数值对比）===")
df = D.features(["SH600000"], ["$close", "$factor", "$volume", "$vwap", "$change"],
                start_time="2020-09-25", end_time="2020-09-25")
print(df.to_string())

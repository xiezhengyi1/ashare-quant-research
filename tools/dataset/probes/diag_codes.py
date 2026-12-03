# -*- coding: utf-8 -*-
"""确认 SZ302132 是否为 SZ002132 的坏代码重复，并找出 csi300 2009-12-29 缺的 2 只。"""
from __future__ import annotations

import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
INST = os.path.join(QLIB_DIR, "instruments")
feat = {x.upper() for x in os.listdir(os.path.join(QLIB_DIR, "features"))}


def load(fn):
    out = defaultdict(list)
    with open(os.path.join(INST, fn), encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                out[p[0]].append((p[1], p[2]))
    return out


def members(iv, day):
    return {c for c, lst in iv.items() for s, e in lst if s <= day <= e}


for fn in ["csi300.txt", "csi500.txt", "csi800.txt", "csi1000.txt", "csiall.txt"]:
    iv = load(fn)
    # 所有 6 位数字代码在 features 中缺失或可疑的
    susp = sorted(c for c in iv if not re.match(r"^(SH|SZ|BJ)\d{6}$", c))
    print(f"{fn:14s} 格式异常代码 {susp}")

    for day in ["2023-12-29", "2024-06-28", "2024-12-31", "2024-11-21", "2025-06-30"]:
        m = members(iv, day)
        if "SZ302132" in m or "SZ002132" in m:
            print(f"   {day}: n={len(m)} SZ302132={('SZ302132' in m)} SZ002132={('SZ002132' in m)}")

print("\n=== SZ302132 / SZ002132 在各文件的区间 ===")
for fn in ["csi300.txt", "csi500.txt", "csi800.txt", "csi1000.txt", "csiall.txt"]:
    iv = load(fn)
    for c in ("SZ302132", "SZ002132"):
        if c in iv:
            print(f"  {fn:14s} {c}: {len(iv[c])} 段 -> {iv[c][:6]}")

print("\n=== 这两个代码在 features 中是否存在 ===")
for c in ("SZ302132", "SZ002132"):
    print(f"  {c}: in features = {c in feat}")

print("\n=== csi300 2009-12-29 缺的 2 只（用 baostock 对照）===")
iv300 = load("csi300.txt")
shipped = members(iv300, "2009-12-29")
print(f"  shipped n={len(shipped)}（含坏代码 SHT00018={('SHT00018' in shipped)}）")
try:
    import baostock as bs
    bs.login()
    rs = bs.query_hs300_stocks(date="2009-12-29")
    bset = set()
    while rs.error_code == "0" and rs.next():
        bset.add(rs.get_row_data()[1].replace(".", "").upper())
    print(f"  baostock n={len(bset)}")
    print(f"  仅 baostock 有（shipped 缺）: {sorted(bset - shipped)}")
    print(f"  仅 shipped 有: {sorted(shipped - bset)}")
    bs.logout()
except Exception as e:  # noqa: BLE001
    print("  baostock FAIL", e)

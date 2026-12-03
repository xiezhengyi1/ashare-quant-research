# -*- coding: utf-8 -*-
"""判定 BJ831167 / BJ873167 是否为真退市：检查它们与 BJ920167 的行情是否重叠（=同一公司双代码）。"""
from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
FEAT = os.path.join(QLIB_DIR, "features")

with open(os.path.join(QLIB_DIR, "calendars", "day.txt"), encoding="utf-8") as f:
    cal = [x.strip() for x in f if x.strip()]


def series(code: str):
    p = os.path.join(FEAT, code.lower(), "close.day.bin")
    a = np.fromfile(p, dtype="<f4")
    start, v = int(a[0]), a[1:]
    dates = cal[start:start + v.size]
    m = np.isfinite(v) & (v > 0)
    return np.array(dates)[m], v[m]


for code in ["BJ831167", "BJ873167", "BJ920167", "BJ839167"]:
    try:
        d, v = series(code)
        print(f"{code:10s} bars={d.size:5d} {d[0] if d.size else '-'} .. {d[-1] if d.size else '-'}")
    except Exception as e:  # noqa: BLE001
        print(f"{code:10s} FAIL {e}")

print()
a_d, a_v = series("BJ831167")
b_d, b_v = series("BJ873167")
c_d, c_v = series("BJ920167")

sa = dict(zip(a_d, a_v))
sb = dict(zip(b_d, b_v))
sc = dict(zip(c_d, c_v))

for name1, s1, name2, s2 in [("BJ831167", sa, "BJ920167", sc), ("BJ873167", sb, "BJ920167", sc),
                             ("BJ831167", sa, "BJ873167", sb)]:
    common = sorted(set(s1) & set(s2))
    print(f"{name1} vs {name2}: 重叠交易日 {len(common)} 天", end="")
    if common:
        eq = sum(1 for d in common if abs(s1[d] - s2[d]) < 1e-6)
        print(f", 价格完全相同 {eq}/{len(common)}  -> {'同一序列（同一公司双代码）' if eq == len(common) else '不同序列'}")
        print(f"   重叠区间 {common[0]} .. {common[-1]}  例: " +
              ", ".join(f"{d}:{s1[d]:.4f}/{s2[d]:.4f}" for d in common[:3]))
    else:
        print("  -> 无重叠（时间上首尾相接或无关）")

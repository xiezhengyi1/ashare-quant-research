# -*- coding: utf-8 -*-
"""诊断自带指数成分文件的异常：
  1) csi300.txt 的 SHT00018 坏代码（应=SH600018）
  2) csi300.txt 2009-12-29..31 只有 298 只 —— 缺哪两只
  3) csi500.txt 359 个交易日为 501 只 —— 多哪一只
"""
from __future__ import annotations

import datetime as dt
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
INST = os.path.join(QLIB_DIR, "instruments")


def load(fn):
    out = defaultdict(list)
    with open(os.path.join(INST, fn), encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                out[p[0]].append((p[1], p[2]))
    return out


def members(iv, day: str) -> set[str]:
    return {c for c, lst in iv.items() for s, e in lst if s <= day <= e}


feat = {x.upper() for x in os.listdir(os.path.join(QLIB_DIR, "features"))}
print(f"features 目录数 {len(feat)}")

for fn, n_exp in (("csi300.txt", 300), ("csi500.txt", 500)):
    iv = load(fn)
    print(f"\n================ {fn} ({len(iv)} 只) ================")
    # 收集所有区间端点作为「段边界」日，逐段检查成分数
    bounds = sorted({s for lst in iv.values() for s, _ in lst})
    issues = []
    for b in bounds:
        m = members(iv, b)
        if len(m) != n_exp:
            issues.append((b, len(m), m))
    print(f"  段起始日 {len(bounds)} 个, 成分数 != {n_exp} 的段 {len(issues)} 个")
    if issues:
        b, k, m = issues[0]
        print(f"  第一处: {b} n={k}")
        if k > n_exp:
            # 找出多余的：该日不在 features 里的代码优先
            extra = sorted(c for c in m if c not in feat)
            print(f"    不在 features 的代码: {extra}")
        else:
            print(f"    成分: {sorted(m)[:6]} ...")
        b2, k2, m2 = issues[-1]
        print(f"  最后一处: {b2} n={k2}")
    # 代码不在 features 里的
    notin = sorted(c for c in iv if c not in feat)
    print(f"  成分代码不在 features/ 中的: {notin}")

    # 具体定位 SZ302132 / SHT00018
    for probe in ("SZ302132", "SHT00018", "SH600018"):
        if probe in iv:
            print(f"  {probe}: {len(iv[probe])} 段, 前3={iv[probe][:3]} 末={iv[probe][-1]}")
        else:
            print(f"  {probe}: 不在 {fn}")

# 缺哪两只（2009-12-29）
iv300 = load("csi300.txt")
print("\n=== csi300 2009-12-29 成分数 ===", len(members(iv300, "2009-12-29")))
print("  SZ302132 是否在 features:", "SZ302132" in feat)

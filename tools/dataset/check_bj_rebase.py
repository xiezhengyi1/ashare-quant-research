# -*- coding: utf-8 -*-
"""量化北交所代码迁移边界上的「复权价重定基」假跳变。

发现：新码 BJ920xxx 的首日 $close 恒为 1.0000，$factor 同时被重算（换锚），
于是把 旧码 -> 新码 拼成连续序列时会产生巨大的假收益；而 $close/$factor（真实价）是连续的。
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
FEAT = os.path.join(QLIB_DIR, "features")

with open(os.path.join(QLIB_DIR, "calendars", "day.txt"), encoding="utf-8") as f:
    cal = [x.strip() for x in f if x.strip()]

rows = {}
with open(os.path.join(QLIB_DIR, "instruments", "all.txt"), encoding="utf-8") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) == 3:
            rows[p[0]] = (p[1], p[2])


def raw_arrays(code):
    """返回与日历对齐、**未做各自掩码**的 (start, dates, close, factor)，保证逐元素可对齐。"""
    out = {}
    start = None
    for field in ("close", "factor"):
        a = np.fromfile(os.path.join(FEAT, code.lower(), field + ".day.bin"), dtype="<f4")
        s, v = int(a[0]), a[1:]
        out[field] = v
        start = s if start is None else start
    dates = np.array(cal[start:start + len(out["close"])])
    return dates, out["close"], out["factor"]


pairs = []
for c, r in sorted(rows.items()):
    if not c.startswith("BJ") or c.startswith("BJ920"):
        continue
    new = "BJ920" + c[-3:]
    nr = rows.get(new)
    if nr and nr[0] > r[1]:
        pairs.append((c, r[1], new, nr[0]))

print(f"旧码->新码 迁移对: {len(pairs)}")
print("新码首日 $close 是否恒为 1.0:")
firstvals = []
jumps_adj, jumps_raw, firsts = [], [], defaultdict(int)
n_skip = 0
for old, old_last, new, new_start in pairs:
    try:
        od, oc, ofac = raw_arrays(old)
        nd, nc, nfac = raw_arrays(new)
        # 旧码最后一个有效收盘
        i_old = np.flatnonzero(np.isfinite(oc) & (ofac > 0))
        i_new = np.flatnonzero(np.isfinite(nc) & (nfac > 0))
        if i_old.size == 0 or i_new.size == 0:
            n_skip += 1
            continue
        i_old, i_new = i_old[-1], i_new[0]
        oraw = oc[i_old] / ofac[i_old]
        nraw = nc[i_new] / nfac[i_new]
        adj_old, adj_new = float(oc[i_old]), float(nc[i_new])
    except Exception:  # noqa: BLE001
        n_skip += 1
        continue
    firstvals.append(adj_new)
    firsts[f"{adj_new:.4f}"] += 1
    jumps_adj.append(adj_new / adj_old - 1.0)
    jumps_raw.append(nraw / oraw - 1.0)

print(f"  参与统计 {len(firstvals)} 对（跳过 {n_skip}），新码首日 $close 取值分布: "
      f"{dict(sorted(firsts.items(), key=lambda x: -x[1])[:5])}")
ja = np.array(jumps_adj)
jr = np.array(jumps_raw)
print(f"\n拼接边界（旧码最后一日 -> 新码首日）收益率:")
print(f"  $close 口径 : 中位 {np.median(ja)*100:+.2f}%  "
      f"p1 {np.percentile(ja,1)*100:+.1f}%  p99 {np.percentile(ja,99)*100:+.1f}%  "
      f"min {ja.min()*100:+.1f}%  max {ja.max()*100:+.1f}%")
print(f"  真实价口径  : 中位 {np.median(jr)*100:+.2f}%  "
      f"p1 {np.percentile(jr,1)*100:+.1f}%  p99 {np.percentile(jr,99)*100:+.1f}%  "
      f"min {jr.min()*100:+.1f}%  max {jr.max()*100:+.1f}%")
print(f"\n  拼接后可被误判为「跌停(<=-9.5%)」的天数: {int((ja <= -0.095).sum())}")
print(f"  拼接后可被误判为「涨停(>=+9.5%)」的天数: {int((ja >= 0.095).sum())}")
print(f"  真实价口径下 |收益| >= 9.5% 的天数: {int((np.abs(jr) >= 0.095).sum())}")
print(f"\n  假跳变最大的 8 例:")
order = np.argsort(-np.abs(ja))[:8]
for i in order:
    old, old_last, new, new_start = pairs[i]
    print(f"    {old:10s}(至{old_last}) -> {new:10s}(自{new_start})  "
          f"$close {ja[i]*100:+8.2f}%   真实价 {jr[i]*100:+7.2f}%")

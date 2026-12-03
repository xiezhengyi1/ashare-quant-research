# -*- coding: utf-8 -*-
"""检查代码迁移边界上「复权价」与「真实价」是否连续。

若 provider 在改代码时重置了 factor，则 $close 序列在边界处会出现假跳变
（例如从 1.93 直接变成 1.00），而 $close/$factor 应该仍然连续。
这直接决定：跨迁移边界的收益率能不能直接用 $close.pct_change()。
"""
from __future__ import annotations

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
FEAT = os.path.join(QLIB_DIR, "features")

with open(os.path.join(QLIB_DIR, "calendars", "day.txt"), encoding="utf-8") as f:
    cal = [x.strip() for x in f if x.strip()]


def load(code: str):
    d = os.path.join(FEAT, code.lower())
    out = {}
    for f in ("close", "factor", "volume"):
        a = np.fromfile(os.path.join(d, f + ".day.bin"), dtype="<f4")
        out[f] = (int(a[0]), a[1:])
    return out


def rows(code: str, tail=None, head=None):
    o = load(code)
    start, close = o["close"]
    fac = o["factor"][1]
    vol = o["volume"][1]
    dates = cal[start:start + close.size]
    idx = range(max(0, close.size - (tail or 0)), close.size) if tail else range(0, head or 0)
    res = []
    for i in idx:
        raw = close[i] / fac[i] if fac[i] else float("nan")
        res.append((dates[i], float(close[i]), float(fac[i]), float(raw), float(vol[i])))
    return res


PAIRS = [("BJ839167", "BJ920167"), ("BJ833819", "BJ920819"), ("BJ430489", "BJ920489")]
for old, new in PAIRS:
    print(f"\n=== {old} (旧码末端) -> {new} (新码前端) ===")
    print(f"{'date':12s} {'$close':>10s} {'$factor':>10s} {'raw=$c/$f':>10s} {'$volume':>14s}")
    for r in rows(old, tail=4):
        print(f"{r[0]:12s} {r[1]:10.4f} {r[2]:10.6f} {r[3]:10.4f} {r[4]:14.1f}")
    print("   ---------- 代码切换 ----------")
    for r in rows(new, head=6):
        print(f"{r[0]:12s} {r[1]:10.4f} {r[2]:10.6f} {r[3]:10.4f} {r[4]:14.1f}")

    a = rows(old, tail=1)[0]
    b = rows(new, head=1)[0]
    print(f"  边界跳变: $close {a[1]:.4f} -> {b[1]:.4f}  ({(b[1]/a[1]-1)*100:+.2f}%)")
    print(f"            raw    {a[3]:.4f} -> {b[3]:.4f}  ({(b[3]/a[3]-1)*100:+.2f}%)")
    print(f"            factor {a[2]:.6f} -> {b[2]:.6f}")

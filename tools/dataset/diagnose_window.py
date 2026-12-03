# -*- coding: utf-8 -*-
"""定位审计员残留差异的最后一块：滚动窗口的边界定义。

已确认（diagnose_diff_names.py）：
  * 所有 only_in_file 名字的流动性排名都是 294–300（在文件里），
    所有 only_in_mine 名字的排名都是 301–304（在文件外）；
  * 所有过滤器（tradable/liq/price/listed）两侧完全相同；
  * 第 300 名与第 301 名的中位成交额相对差只有 2e-4 ~ 6e-3。
  => 这是**纯边界翻转**，由中位数的微小数值差异引起。

本脚本枚举窗口定义变体，看哪一个能精确复现审计员的 6 个差异日清单。
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
FEAT = os.path.join(QLIB_DIR, "features")
TOP_N, MIN_LISTED, DROP, MINP = 300, 250, 0.30, 1.0

AUD = {
    "2005-01-04": (["SH600571"], ["SH600728"]),
    "2005-12-30": (["SH600160"], ["SH600169"]),
    "2006-01-04": (["SH600531", "SZ002031"], ["SZ000561", "SZ000921"]),
    "2006-12-29": (["SZ000527"], ["SZ002025"]),
    "2007-01-04": (["SH600406", "SH600713", "SZ000767"], ["SH600595", "SH600809", "SH600815"]),
    "2007-12-28": (["SZ000726", "SZ000793", "SZ000938"], ["SH600180", "SH600389", "SH600501"]),
}

# (标签, 窗口起始偏移(=t-w0), 窗口结束偏移(=t-we))
WINDOWS = [
    ("mine  [t-59, t]  (60d)", 59, 0),
    ("      [t-60, t]  (61d)", 60, 0),
    ("      [t-59, t-1](60d,不含t)", 59, 1),
    ("      [t-60, t-1](60d,不含t)", 60, 1),
    ("      [t-58, t]  (59d)", 58, 0),
    ("      [t-19, t]  (20d)", 19, 0),
    ("      [t-119,t]  (120d)", 119, 0),
]


def is_index(c):
    u = c.upper()
    return u.startswith("SH000") or u.startswith("SZ399")


def main() -> int:
    with open(os.path.join(QLIB_DIR, "calendars", "day.txt"), encoding="utf-8") as f:
        cal = [x.strip() for x in f if x.strip()]
    cal_idx = {d: i for i, d in enumerate(cal)}
    dirs = sorted(x for x in os.listdir(FEAT) if os.path.isdir(os.path.join(FEAT, x)))
    codes = [c for c in dirs if not is_index(c)]
    n, m = len(codes), len(cal)

    file_sets: dict[str, set[str]] = defaultdict(set)
    with open(os.path.join(QLIB_DIR, "instruments", "univ_liquid300.txt"), encoding="utf-8") as f:
        for line in f:
            q = line.rstrip("\n").split("\t")
            if len(q) != 3:
                continue
            si, ei = cal_idx.get(q[1]), cal_idx.get(q[2])
            if si is None or ei is None:
                continue
            for t in range(si, ei + 1):
                file_sets[cal[t]].add(q[0].upper())

    AMT = np.full((n, m), np.nan, dtype=np.float32)
    CLS = np.full((n, m), np.nan, dtype=np.float32)
    FAC = np.full((n, m), np.nan, dtype=np.float32)
    VOL = np.full((n, m), np.nan, dtype=np.float32)
    for i, code in enumerate(codes):
        cd = os.path.join(FEAT, code)
        for field, M in (("amount", AMT), ("close", CLS), ("factor", FAC), ("volume", VOL)):
            p = os.path.join(cd, f"{field}.day.bin")
            if not os.path.exists(p):
                continue
            a = np.fromfile(p, dtype="<f4")
            if a.size < 2:
                continue
            s = int(a[0])
            M[i, s:s + a.size - 1] = a[1:]
    FIN = np.isfinite(CLS)
    FIRST = np.full(n, -1, dtype=np.int32)
    for i in range(n):
        f = np.flatnonzero(FIN[i])
        if f.size:
            FIRST[i] = int(f[0])

    def run(t, back, fwd):
        w0 = max(0, t - back)
        we = t - fwd
        if we < w0:
            return set()
        with np.errstate(all="ignore"):
            med = np.nanmedian(AMT[:, w0:we + 1], axis=1)
        fac = FAC[:, t]
        with np.errstate(all="ignore"):
            raw = CLS[:, t] / np.where(np.isfinite(fac) & (fac > 0), fac, np.nan)
        elig = (np.isfinite(CLS[:, t]) & np.isfinite(VOL[:, t]) & (VOL[:, t] > 0)
                & np.isfinite(med) & (med > 0)
                & np.isfinite(raw) & (raw >= MINP)
                & (FIRST >= 0) & ((t - FIRST) >= (MIN_LISTED - 1)))
        cand = np.flatnonzero(elig)
        if cand.size == 0:
            return set()
        order = cand[np.argsort(med[cand], kind="stable")]
        kept = order[int(order.size * DROP):]
        top = kept[np.argsort(-med[kept], kind="stable")][:TOP_N]
        return {codes[int(x)].upper() for x in top}

    print(f"{'window':30s} " + " ".join(f"{d[2:]}" for d in sorted(AUD)) + "   matches")
    for label, back, fwd in WINDOWS:
        nds, matched = [], 0
        for d in sorted(AUD):
            t = cal_idx[d]
            s = run(t, back, fwd)
            fs = file_sets[d]
            only_f = sorted(fs - s)
            only_v = sorted(s - fs)
            nds.append(len(only_f) + len(only_v))
            if only_f == sorted(AUD[d][0]) and only_v == sorted(AUD[d][1]):
                matched += 1
        print(f"{label:30s} " + " ".join(f"{x:6d}" for x in nds)
              + f"   {matched}/6 完全复现审计员清单")
    print("\n审计员报告的差异数:        " + " ".join(
        f"{len(AUD[d][0]) + len(AUD[d][1]):6d}" for d in sorted(AUD)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

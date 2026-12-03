# -*- coding: utf-8 -*-
"""归因审计员在 univ_liquid300 上观察到的早期年份差异（2005–2007 每天差 1–7 只）。

做法：在审计员给出的三个样例日期上，用**若干实现变体**重算名单，
与交付文件比对，看哪一个变体能复现审计员描述的差异形态。

变体：
  V0 = make_universe.py 的原始实现（基线，应与文件 100% 一致）
  V1 = listed_days 用「已观测 bar 数」而非「自首个 bar 起的日历交易日数」   ← 首要嫌疑
  V2 = 中位成交额窗口加 min_periods=20（有效值不足 20 则视为 NaN）
  V3 = 剔除最低 30% 改用「分位数阈值」而非「整数下标截断」
  V4 = 排名 tie-break 用 first-occurrence 而非 stable（按代码字典序）

审计员样例：
  2005-01-04 差 1 只：file 有 SZ000520、他算的是 SH600728
  2006-01-04 差 3 只
  2007-12-28 差 7 只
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

TOP_N, MIN_LISTED, MW, DROP, MINP = 300, 250, 60, 0.30, 1.0
DATES = ["2005-01-04", "2006-01-04", "2007-12-28"]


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
    print(f"股票 {n} 只, 日历 {m} 天")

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
    # 已观测 bar 数（前缀和）
    NBARS = np.cumsum(FIN, axis=1).astype(np.int32)

    # 文件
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
    cmap = {c.upper(): i for i, c in enumerate(codes)}

    def run(t: int, variant: str, minp: int = 20):
        w0 = max(0, t - (MW - 1))
        win = AMT[:, w0:t + 1]
        if variant == "V2":
            valid = np.sum(np.isfinite(win), axis=1)
            med = np.where(valid >= minp, np.nanmedian(win, axis=1), np.nan).astype(np.float64)
        else:
            med = np.nanmedian(win, axis=1)
        fac = FAC[:, t]
        raw = CLS[:, t] / np.where(np.isfinite(fac) & (fac > 0), fac, np.nan)
        if variant == "V1":
            listed_ok = (FIRST >= 0) & ((NBARS[:, t] - 1) >= (MIN_LISTED - 1))
        else:
            listed_ok = (FIRST >= 0) & ((t - FIRST) >= (MIN_LISTED - 1))
        elig = (np.isfinite(CLS[:, t]) & np.isfinite(VOL[:, t]) & (VOL[:, t] > 0)
                & np.isfinite(med) & (med > 0)
                & np.isfinite(raw) & (raw >= MINP) & listed_ok)
        cand = np.flatnonzero(elig)
        if cand.size == 0:
            return set()
        order = cand[np.argsort(med[cand], kind="stable")]
        if variant == "V3":
            thr = np.nanquantile(med[cand], DROP)
            kept = order[med[order] > thr]
        else:
            kept = order[int(order.size * DROP):]
        top = kept[np.argsort(-med[kept], kind="stable")][:TOP_N]
        return {codes[int(x)].upper() for x in top}

    print(f"\n{'date':12s} {'variant':22s} {'n':>5s} {'diff':>5s}  only_in_file / only_in_variant")
    AUD = {"2005-01-04": 1, "2006-01-04": 3, "2007-12-28": 7}
    for d in DATES:
        t = cal_idx[d]
        fs = file_sets[d]
        variants = [("V0 baseline(no min_periods)", "V0", 20),
                    ("V1 listed=bar_count", "V1", 20),
                    ("V3 drop by quantile thr", "V3", 20)]
        variants += [(f"V2 min_periods={k}", "V2", k) for k in (5, 10, 15, 20, 25, 30, 40, 60)]
        for label, v, mp in variants:
            s = run(t, v, mp)
            only_f = sorted(fs - s)
            only_v = sorted(s - fs)
            nd = len(only_f) + len(only_v)
            mark = "  <== 与文件一致" if nd == 0 else ""
            if nd and abs(nd - AUD[d]) <= 1:
                mark = f"  <== 与审计员报告的差异数 {AUD[d]} 接近"
            print(f"{d:12s} {label:22s} {len(s):5d} {nd:5d}  {only_f[:5]} / {only_v[:5]}{mark}")
        print(f"{'':12s} {'FILE':22s} {len(fs):5d}     审计员报告差异数={AUD[d]}")
        print(f"{'':12s} file 有 SZ000520={'SZ000520' in fs}  file 有 SH600728={'SH600728' in fs}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())

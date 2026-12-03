# -*- coding: utf-8 -*-
"""逐名诊断：审计员残留差异里的每一只，究竟是哪一条过滤/排序规则把它分到了不同侧。

对每个差异日的 only_file / only_mine 名字，打印：
  med(60日中位成交额) / raw_close(真实价) / volume / listed_days(t-FIRST) / 在候选中的流动性排名
并与各阈值对照，看是哪一条边界翻转。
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

AUD = {
    "2005-01-04": (["SH600571"], ["SH600728"]),
    "2005-12-30": (["SH600160"], ["SH600169"]),
    "2006-01-04": (["SH600531", "SZ002031"], ["SZ000561", "SZ000921"]),
    "2006-12-29": (["SZ000527"], ["SZ002025"]),
    "2007-01-04": (["SH600406", "SH600713", "SZ000767"], ["SH600595", "SH600809", "SH600815"]),
    "2007-12-28": (["SZ000726", "SZ000793", "SZ000938"], ["SH600180", "SH600389", "SH600501"]),
}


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
    cmap = {c.upper(): i for i, c in enumerate(codes)}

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
    BINSTART = np.full(n, -1, dtype=np.int32)
    for i, code in enumerate(codes):
        f = np.flatnonzero(FIN[i])
        if f.size:
            FIRST[i] = int(f[0])
        a = np.fromfile(os.path.join(FEAT, code, "close.day.bin"), dtype="<f4")
        if a.size >= 1:
            BINSTART[i] = int(a[0])

    for d in sorted(AUD):
        t = cal_idx[d]
        w0 = max(0, t - (MW - 1))
        with np.errstate(all="ignore"):
            med = np.nanmedian(AMT[:, w0:t + 1], axis=1)
        fac = FAC[:, t]
        with np.errstate(all="ignore"):
            raw = CLS[:, t] / np.where(np.isfinite(fac) & (fac > 0), fac, np.nan)
        tradable = np.isfinite(CLS[:, t]) & np.isfinite(VOL[:, t]) & (VOL[:, t] > 0)
        liq_ok = np.isfinite(med) & (med > 0)
        price_ok = np.isfinite(raw) & (raw >= MINP)
        listed_days = np.where(FIRST >= 0, t - FIRST, -1)
        listed_ok = (FIRST >= 0) & (listed_days >= (MIN_LISTED - 1))
        elig = tradable & liq_ok & price_ok & listed_ok
        cand = np.flatnonzero(elig)
        # 候选内按流动性降序的排名（1 = 最高）
        order_desc = cand[np.argsort(-med[cand], kind="stable")]
        rank = {int(c): i + 1 for i, c in enumerate(order_desc)}
        n_cand = cand.size
        k = int(n_cand * DROP)
        thr_med = np.sort(med[cand])[k] if n_cand > k else np.nan

        print(f"\n================ {d} ================")
        print(f"  候选 {n_cand} 只, 剔除最低 30% 的 k={k}, 第 k 个 med 阈值={thr_med:.4g}, "
              f"入选=前 {TOP_N} 名")
        fs = file_sets[d]
        mine = {codes[int(x)].upper() for x in order_desc[:TOP_N]}
        print(f"  文件 {len(fs)} 只 / 我的重算 {len(mine)} 只 / 差 {len(fs ^ mine)}")
        for side, names in (("only_in_file", AUD[d][0]), ("only_in_mine", AUD[d][1])):
            for c in names:
                i = cmap.get(c)
                if i is None:
                    print(f"    {side} {c}: 不在 features/（?!）")
                    continue
                print(f"    {side:14s} {c}: med={med[i]:.6g} rank={rank.get(i, '-')}"
                      f"/{n_cand}  raw={raw[i]:.4f} vol={VOL[i, t]:.4g} "
                      f"listed_days={listed_days[i]} in_file_now={c in fs} in_mine_now={c in mine}")
                print(f"       过滤器: tradable={bool(tradable[i])} liq_ok={bool(liq_ok[i])} "
                      f"price_ok={bool(price_ok[i])} listed_ok={bool(listed_ok[i])} "
                      f"eligible={bool(elig[i])}  "
                      f"bin_start={BINSTART[i]} (t-FIRST={listed_days[i] if FIRST[i]>=0 else '-'}, "
                      f"t-binstart={t-BINSTART[i] if BINSTART[i]>=0 else '-'})")
        # 第 300/301 名附近的流动性值（看是否并列/阈值翻转）
        if n_cand > TOP_N:
            srt = med[order_desc]
            print(f"    第 {TOP_N} 名 med={srt[TOP_N-1]:.6g}, "
                  f"第 {TOP_N+1} 名 med={srt[TOP_N]:.6g}, "
                  f"相对差={abs(srt[TOP_N-1]-srt[TOP_N])/max(1e-12,abs(srt[TOP_N-1])):.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""验证审计员的剩余差异是否由「候选池只加载了文件出现过的 3,021 只」造成。

审计员报告（按我的口径改完 min_periods / 30% 截断 / listed_days 之后仍存在的差异）：
  2005-01-04  J=0.993355  only_file=['SH600571']                        only_mine=['SH600728']
  2005-12-30  J=0.993355  only_file=['SH600160']                        only_mine=['SH600169']
  2006-01-04  J=0.986755  only_file=['SH600531','SZ002031']             only_mine=['SZ000561','SZ000921']
  2006-12-29  J=0.993355  only_file=['SZ000527']                        only_mine=['SZ002025']
  2007-01-04  J=0.980198  only_file=['SH600406','SH600713','SZ000767']  only_mine=['SH600595','SH600809','SH600815']
  2007-12-28  J=0.980198  only_file=['SZ000726','SZ000793','SZ000938']  only_mine=['SH600180','SH600389','SH600501']

假设：审计员的候选池 = univ_liquid300.txt 出现过的 3,021 只（省内存），
      而文件是用**全部 6,157 只非指数目录**做排名后选出来的。
      候选池变小 -> 「剔除最低 30%」这一步剔除的股票变少 -> 排名整体位移 -> 300 名边界翻转。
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

    # 文件集合 + 出现过的代码（= 审计员的候选池）
    file_sets: dict[str, set[str]] = defaultdict(set)
    pool_codes: set[str] = set()
    with open(os.path.join(QLIB_DIR, "instruments", "univ_liquid300.txt"), encoding="utf-8") as f:
        for line in f:
            q = line.rstrip("\n").split("\t")
            if len(q) != 3:
                continue
            pool_codes.add(q[0].upper())
            si, ei = cal_idx.get(q[1]), cal_idx.get(q[2])
            if si is None or ei is None:
                continue
            for t in range(si, ei + 1):
                file_sets[cal[t]].add(q[0].upper())
    print(f"features 非指数目录 {n} 只；文件出现过 {len(pool_codes)} 只（审计员的候选池）")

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
    in_pool = np.array([codes[i].upper() in pool_codes for i in range(n)])

    def run(t: int, restrict_pool: bool):
        w0 = max(0, t - (MW - 1))
        with np.errstate(all="ignore"):
            med = np.nanmedian(AMT[:, w0:t + 1], axis=1)
        fac = FAC[:, t]
        raw = CLS[:, t] / np.where(np.isfinite(fac) & (fac > 0), fac, np.nan)
        elig = (np.isfinite(CLS[:, t]) & np.isfinite(VOL[:, t]) & (VOL[:, t] > 0)
                & np.isfinite(med) & (med > 0)
                & np.isfinite(raw) & (raw >= MINP)
                & (FIRST >= 0) & ((t - FIRST) >= (MIN_LISTED - 1)))
        if restrict_pool:
            elig = elig & in_pool
        cand = np.flatnonzero(elig)
        if cand.size == 0:
            return set(), 0
        order = cand[np.argsort(med[cand], kind="stable")]
        kept = order[int(order.size * DROP):]
        top = kept[np.argsort(-med[kept], kind="stable")][:TOP_N]
        return {codes[int(x)].upper() for x in top}, cand.size

    print(f"\n{'date':12s} {'pool':>16s} {'n_cand':>7s} {'n':>4s} {'diff':>5s}  "
          f"only_file / only_variant")
    all_ok_full = all_ok_pool = True
    for d in sorted(AUD):
        t = cal_idx[d]
        fs = file_sets[d]
        af, am = AUD[d]
        for label, rp in (("full 6157", False), ("pool 3021 (auditor)", True)):
            s, nc = run(t, rp)
            only_f = sorted(fs - s)
            only_v = sorted(s - fs)
            nd = len(only_f) + len(only_v)
            if rp:
                match = (only_f == sorted(af) and only_v == sorted(am))
                print(f"{d:12s} {label:>16s} {nc:7d} {len(s):4d} {nd:5d}  "
                      f"{only_f} / {only_v}"
                      + ("   <== 与审计员清单**完全一致**" if match else ""))
                all_ok_pool = all_ok_pool and match
            else:
                print(f"{d:12s} {label:>16s} {nc:7d} {len(s):4d} {nd:5d}  "
                      f"{only_f[:4]} / {only_v[:4]}"
                      + ("   <== 与文件一致" if nd == 0 else ""))
                all_ok_full = all_ok_full and (nd == 0)
        # 审计员的 only_mine 名字是否根本不在他的池子里
        notin = [c for c in am if c not in pool_codes]
        if notin:
            print(f"{'':12s}   ⚠ 审计员 only_mine 里不在 3021 池的: {notin}")
    print(f"\n结论: 全量 6157 池 -> {'全部与文件一致' if all_ok_full else '有差异'}; "
          f"限制 3021 池 -> {'6/6 完全复现审计员清单' if all_ok_pool else '未完全复现'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

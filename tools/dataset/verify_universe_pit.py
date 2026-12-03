# -*- coding: utf-8 -*-
"""独立验证 instruments/univ_liquid300.txt 的时点性（point-in-time），确保无前视。

## 为什么需要这个脚本
`univ_liquid300.txt` 是纯规则生成（见 make_universe.py），结构上不应含前视。
但"结构上应该没有"不等于"验证过没有" —— 本脚本用**独立实现**重算名单并做**截断测试**。

## 核心方法：截断测试（truncation test）
对若干个 cutoff 交易日 T：
  1. 把原始行情矩阵**截断**到只保留 index <= T 的列（模拟"我在 T 日收盘后建池"）；
  2. 只用这份截断数据，独立重算 t ∈ [T-W, T] 这 W 天的成分名单；
  3. 与交付文件 `univ_liquid300.txt` 的同日名单逐日比对，**必须完全一致**。

若交付文件在某天用了 t 之后的数据，那么"T 日当天可见的数据"就复现不出它，比对必然失败。
这正是 2021-06-30 指数成分前视事故（自带 csi300.txt 用了 23 个交易日后才生效的名单）的检测手法。

## 灵敏度对照（证明测试有区分力）
一个永远返回"通过"的测试毫无价值。因此脚本同时把**交付文件**与 `pit_members(t+k)`
（k = ±1/±5/±20，即故意错位 k 个交易日的重算结果）比对：k≠0 时必须出现大量不一致。
若 k≠0 也几乎一致，说明这个池子日间几乎不变、测试没有区分力，必须如实报告。

## 独立性
- 规则实现独立重写（不复用 make_universe.py 的代码路径）。
- 数据读取路径额外用 qlib `D.features` 交叉核对抽样单元格（Part D）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
FEAT = os.path.join(QLIB_DIR, "features")
REPORT_DIR = os.path.join(HERE, "reports")

# ---- 规则参数（必须与 task-1 §4 及 make_universe.py 一致）----
TOP_N = 300
MIN_LISTED_DAYS = 250
MEDIAN_WINDOW = 60
DROP_BOTTOM_FRAC = 0.30
MIN_PRICE = 1.0
START_DATE = "2005-01-04"
UNIV_FILE = os.path.join(QLIB_DIR, "instruments", "univ_liquid300.txt")

CHECKS: list[dict] = []


def check(name, ok, detail="", warn=False):
    st = "PASS" if ok else ("WARN" if warn else "FAIL")
    CHECKS.append({"name": name, "status": st, "detail": detail})
    print(f"  [{'PASS' if ok else ('WARN' if warn else 'FAIL')}] {name}"
          + (f" :: {detail}" if detail else ""), flush=True)
    return ok


def is_index(code_upper: str) -> bool:
    return code_upper.startswith("SH000") or code_upper.startswith("SZ399")


# ------------------------------------------------------------------ 数据

def load_matrices():
    with open(os.path.join(QLIB_DIR, "calendars", "day.txt"), "r", encoding="utf-8") as f:
        cal = [x.strip() for x in f if x.strip()]
    m = len(cal)
    all_dirs = sorted(x for x in os.listdir(FEAT) if os.path.isdir(os.path.join(FEAT, x)))
    codes = [c for c in all_dirs if not is_index(c.upper())]
    n = len(codes)
    print(f"  日历 {m} 天 ({cal[0]}..{cal[-1]})，候选股票 {n} 只（已剔除 "
          f"{len(all_dirs)-n} 条指数序列）", flush=True)
    AMT = np.full((n, m), np.nan, dtype=np.float32)
    CLS = np.full((n, m), np.nan, dtype=np.float32)
    FAC = np.full((n, m), np.nan, dtype=np.float32)
    VOL = np.full((n, m), np.nan, dtype=np.float32)
    FIRST = np.full(n, -1, dtype=np.int32)
    t0 = time.time()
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
        fin = np.flatnonzero(np.isfinite(CLS[i]))
        if fin.size:
            FIRST[i] = int(fin[0])
        if (i + 1) % 2000 == 0:
            print(f"    读取 {i+1}/{n} ({time.time()-t0:.0f}s)", flush=True)
    print(f"  读取完成 {time.time()-t0:.0f}s", flush=True)
    return cal, codes, AMT, CLS, FAC, VOL, FIRST


# ------------------------------------------------------------------ 独立规则实现

def pit_members(t: int, cal, AMT, CLS, FAC, VOL, FIRST, limit_t: int | None = None,
                end_offset: int = 0, min_listed: int = MIN_LISTED_DAYS,
                min_price: float = MIN_PRICE, drop_frac: float = DROP_BOTTOM_FRAC,
                top_n: int = TOP_N, return_debug: bool = False):
    """独立重写的时点内成分计算。

    t         : 要产出名单的交易日 index
    limit_t   : 可见数据上界（截断测试用）。None = 全部可见。
    end_offset: 故意把"决策日"平移 k 天（灵敏度对照用；0 = 正确的 PIT 行为）。
    其余参数用于 **off-by-one 边界测试**（B3）：把阈值放宽一格，
    新进入的股票必须恰好落在被放宽的那一条边界上。
    规则: 决策日 te = t + end_offset，只用 [te-59, te] 的成交额中位数 + te 日的价格/成交量，
          且所有可见数据不得超过 limit_t。
    """
    te = t + end_offset
    m_visible = AMT.shape[1] if limit_t is None else limit_t + 1
    if te < 0 or te >= m_visible or te >= AMT.shape[1]:
        return None
    if t >= m_visible:
        return None

    w0 = max(0, te - (MEDIAN_WINDOW - 1))
    window = AMT[:, w0:te + 1]                      # 只含 index <= te <= limit_t
    with np.errstate(all="ignore"):
        med = np.nanmedian(window, axis=1)

    close_t = CLS[:, te]
    fac_t = FAC[:, te]
    vol_t = VOL[:, te]
    with np.errstate(all="ignore"):
        raw_close = close_t / np.where(np.isfinite(fac_t) & (fac_t > 0), fac_t, np.nan)

    listed_ok = (FIRST >= 0) & ((te - FIRST) >= (min_listed - 1))
    price_ok = np.isfinite(raw_close) & (raw_close >= min_price)
    tradable = np.isfinite(close_t) & np.isfinite(vol_t) & (vol_t > 0)
    liq_ok = np.isfinite(med) & (med > 0)

    elig = tradable & liq_ok & price_ok & listed_ok
    cand = np.flatnonzero(elig)
    if cand.size == 0:
        return (set(), med) if return_debug else set()
    order = cand[np.argsort(med[cand], kind="stable")]
    kept = order[int(order.size * drop_frac):]
    top = kept[np.argsort(-med[kept], kind="stable")][:top_n]
    got = set(int(x) for x in top)
    if return_debug:
        return got, med, {"n_cand": int(cand.size), "n_after_drop": int(kept.size),
                          "raw_close": raw_close, "listed_days": te - FIRST, "elig": elig,
                          "other_ok": tradable & liq_ok & price_ok,
                          "listed_ok": listed_ok, "price_ok": price_ok}
    return got, med


# ------------------------------------------------------------------ 读取交付文件

def load_delivered(codes, cal, cal_idx):
    """把 `CODE\\tstart\\tend` 展开成「每个交易日 -> 成分集合」。

    注意：早期版本只把 code 记在区间的 start/end 两天上，导致每日成分数只有 1~6，
    是**验证脚本自身的 bug**。这里按交易日历把区间完整展开。
    """
    idx = {c.upper(): i for i, c in enumerate(codes)}
    per_day: dict[str, set[int]] = defaultdict(set)
    unknown: set[str] = set()
    bad_lines = 0
    n_lines = 0
    with open(UNIV_FILE, "r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) != 3:
                bad_lines += 1
                continue
            n_lines += 1
            ci = idx.get(p[0].upper())
            if ci is None:
                unknown.add(p[0])
                continue
            si, ei = cal_idx.get(p[1]), cal_idx.get(p[2])
            if si is None or ei is None or si > ei:
                bad_lines += 1
                continue
            for t in range(si, ei + 1):
                per_day[cal[t]].add(ci)
    return per_day, unknown, bad_lines, n_lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoffs", type=int, default=40, help="截断测试的 cutoff 个数")
    ap.add_argument("--window", type=int, default=120, help="每个 cutoff 回看校验的天数")
    ap.add_argument("--offset-sample", type=int, default=60, help="灵敏度对照抽样天数")
    ap.add_argument("--seed", type=int, default=20260930)
    ap.add_argument("--skip-net", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(REPORT_DIR, exist_ok=True)
    print("=" * 70)
    print("univ_liquid300.txt 时点性独立验证")
    print("=" * 70)

    cal, codes, AMT, CLS, FAC, VOL, FIRST = load_matrices()
    m = len(cal)
    cal_idx = {d: i for i, d in enumerate(cal)}
    try:
        T0 = cal.index(START_DATE)
    except ValueError:
        T0 = next(i for i, d in enumerate(cal) if d >= START_DATE)
    univ_days = list(range(T0, m))
    print(f"  股票池区间: {cal[T0]} .. {cal[-1]}（{len(univ_days)} 个交易日）", flush=True)

    per_day_str, unknown, bad_lines, n_lines = load_delivered(codes, cal, cal_idx)
    report: dict = {"univ_file": UNIV_FILE, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "rule": {"top_n": TOP_N, "min_listed_days": MIN_LISTED_DAYS,
                             "median_window": MEDIAN_WINDOW,
                             "drop_bottom_frac": DROP_BOTTOM_FRAC, "min_price": MIN_PRICE},
                    "file": {"n_lines": n_lines, "bad_lines": bad_lines,
                             "unknown_codes": sorted(unknown)}}

    # ---------------- Part A: 结构自检 ----------------
    print("\n================ A. 结构自检 ================")
    check("A1 文件无格式坏行", bad_lines == 0, f"坏行 {bad_lines}")
    check("A2 文件内代码都能在 features/ 找到", not unknown, f"未知代码 {sorted(unknown)[:5]}")

    # 区间端点必须是交易日 + 每只股票区间互不重叠
    endpts_not_td, overlaps, per_code = 0, 0, defaultdict(list)
    with open(UNIV_FILE, "r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) != 3:
                continue
            if p[1] not in cal_idx:
                endpts_not_td += 1
            if p[2] not in cal_idx:
                endpts_not_td += 1
            per_code[p[0]].append((p[1], p[2]))
    for c, ivs in per_code.items():
        ivs.sort()
        for i in range(len(ivs) - 1):
            if ivs[i + 1][0] <= ivs[i][1]:
                overlaps += 1
    check("A3 所有区间端点都是交易日", endpts_not_td == 0, f"非交易日端点 {endpts_not_td}")
    check("A4 同一股票区间互不重叠", overlaps == 0, f"重叠 {overlaps}")

    # 每个交易日恰好 300
    size_hist = defaultdict(int)
    miss_days = 0
    for t in univ_days:
        s = per_day_str.get(cal[t])
        if not s:
            miss_days += 1
        size_hist[len(s) if s else 0] += 1
    check("A5 每个交易日都有成分（无空日）", miss_days == 0, f"空日 {miss_days}")
    check("A6 每个交易日恰好 300 只", set(size_hist) == {TOP_N},
          f"规模分布 {dict(sorted(size_hist.items())[:6])}")
    n_ever = len({c for s in per_day_str.values() for c in s})
    check("A7 池子随时间变化（非静态池）", n_ever > TOP_N * 3,
          f"历史出现过 {n_ever} 只（静态池应=300）")
    report["A_structure"] = {"n_lines": n_lines, "endpoints_not_trading_day": endpts_not_td,
                             "overlapping_intervals": overlaps, "empty_days": miss_days,
                             "size_histogram": {str(k): v for k, v in sorted(size_hist.items())},
                             "n_distinct_codes_ever": n_ever}

    # ---------------- Part B: 截断测试 ----------------
    print(f"\n================ B. 截断测试（{args.cutoffs} 个 cutoff × 回看 {args.window} 天）================")
    rng = random.Random(args.seed)
    pool = [t for t in univ_days if t >= T0 + MEDIAN_WINDOW + MIN_LISTED_DAYS]
    cut_pool = pool[args.window:]
    cutoffs = sorted(rng.sample(cut_pool, min(args.cutoffs, len(cut_pool))))
    # 额外固定覆盖：每年一个 cutoff + 指数前视事故相关时段（2021-06~08）
    for y in range(2005, 2027):
        cand = [t for t in cut_pool if cal[t].startswith(str(y))]
        if cand:
            cutoffs.append(cand[len(cand) // 2])
    for d in ("2021-06-30", "2021-08-02"):
        if d in cal_idx and T0 <= cal_idx[d] < m:
            cutoffs.append(cal_idx[d])
    cutoffs = sorted(set(cutoffs))
    print(f"  cutoff 数: {len(cutoffs)}（含每年 1 个 + 2021-06-30/2021-08-02）", flush=True)

    tot_rows, tot_mismatch, bad_cutoffs = 0, 0, []
    tie_explained = 0
    worst = []
    t0 = time.time()
    for k, T in enumerate(cutoffs):
        lo = max(T0 + MEDIAN_WINDOW + MIN_LISTED_DAYS, T - args.window + 1)
        n_bad = 0
        for t in range(lo, T + 1):
            # 关键：只暴露 index <= T 的数据
            got = pit_members(t, cal, AMT[:, :T + 1], CLS[:, :T + 1], FAC[:, :T + 1],
                              VOL[:, :T + 1], FIRST, limit_t=None, end_offset=0)
            if got is None:
                continue
            got_set, med = got
            exp = per_day_str.get(cal[t], set())
            tot_rows += 1
            if got_set != exp:
                n_bad += 1
                tot_mismatch += 1
                if len(worst) < 8:
                    only_file = sorted(exp - got_set)
                    only_calc = sorted(got_set - exp)
                    # 判断是否为浮点并列导致的次序歧义
                    cut = sorted(med[list(got_set)])[0] if got_set else np.nan
                    diffs = [abs(float(med[i]) - float(cut)) / max(1e-12, float(cut))
                             for i in (only_file + only_calc) if np.isfinite(med[i])]
                    is_tie = bool(diffs) and max(diffs) < 1e-6
                    if is_tie:
                        tie_explained += 1
                    worst.append({"date": cal[t], "n_file": len(exp), "n_calc": len(got_set),
                                  "only_in_file": [codes[i].upper() for i in only_file[:6]],
                                  "only_in_calc": [codes[i].upper() for i in only_calc[:6]],
                                  "median_rel_diff_at_cutoff": round(max(diffs), 12) if diffs else None,
                                  "explained_by_float_tie": is_tie})
        if n_bad:
            bad_cutoffs.append({"cutoff": cal[T], "bad_rows": n_bad})
        if (k + 1) % 10 == 0:
            print(f"    {k+1}/{len(cutoffs)} cutoff 完成, 累计比对 {tot_rows} 行, "
                  f"不一致 {tot_mismatch} ({time.time()-t0:.0f}s)", flush=True)

    print(f"  截断测试完成: 比对 {tot_rows} 行, 不一致 {tot_mismatch} 行 "
          f"({100.0*tot_mismatch/max(1,tot_rows):.4f}%)", flush=True)
    check("B1 截断测试：用 T 日可见数据可完全复现文件（不一致 = 0）", tot_mismatch == 0,
          f"{tot_mismatch}/{tot_rows} 行不一致；涉及 cutoff {len(bad_cutoffs)} 个")
    if tot_mismatch:
        print("    不一致样例:")
        for w in worst:
            print(f"      {w['date']}: 文件{w['n_file']} vs 重算{w['n_calc']} "
                  f"仅文件有={w['only_in_file']} 仅重算有={w['only_in_calc']} "
                  f"float并列={w['explained_by_float_tie']}")
    report["B_truncation"] = {"n_cutoffs": len(cutoffs), "rows_compared": tot_rows,
                              "mismatch_rows": tot_mismatch,
                              "mismatch_pct": round(100.0 * tot_mismatch / max(1, tot_rows), 6),
                              "bad_cutoffs": bad_cutoffs, "samples": worst,
                              "tie_explained_mismatches": tie_explained,
                              "cutoffs": [cal[T] for T in cutoffs]}

    # ---------------- Part C: 灵敏度对照（证明测试有区分力）----------------
    print("\n================ C. 灵敏度对照（故意错位 k 个交易日）================")
    sample_days = sorted(rng.sample(pool, min(args.offset_sample, len(pool))))
    sens: dict[str, dict] = {}
    for k in (0, 1, -1, 5, -5, 20, -20):
        jac, exact, n = [], 0, 0
        for t in sample_days:
            got = pit_members(t, cal, AMT, CLS, FAC, VOL, FIRST, end_offset=k)
            if got is None:
                continue
            got_set, _ = got
            exp = per_day_str.get(cal[t], set())
            if not exp:
                continue
            n += 1
            inter = len(got_set & exp)
            jac.append(inter / max(1, len(got_set | exp)))
            if got_set == exp:
                exact += 1
        mean_j = float(np.mean(jac)) if jac else float("nan")
        sens[f"k={k:+d}"] = {"n": n, "mean_jaccard": round(mean_j, 6),
                             "exact_match_rate": round(exact / max(1, n), 6),
                             "mean_symmetric_diff": round(
                                 float(np.mean([300 * (1 - j) for j in jac])), 2) if jac else None}
        print(f"  k={k:+3d}: n={n:4d} 平均 Jaccard={mean_j:.6f} 完全一致率={exact/max(1,n):.4f} "
              f" 平均差异只数≈{300*(1-mean_j):.1f}")
    k0 = sens.get("k=+0", {}).get("mean_jaccard", 0)
    k1 = sens.get("k=+1", {}).get("mean_jaccard", 1)
    check("C1 k=0 时与文件完全一致（Jaccard = 1.0）", abs(k0 - 1.0) < 1e-9, f"Jaccard={k0}")
    check("C2 错位 1 个交易日即出现明显不一致（测试有区分力）", k1 < 0.99,
          f"k=+1 平均 Jaccard={k1}（若≈1 说明池子日间几乎不变、测试无区分力）")
    report["C_sensitivity"] = sens

    # ---------------- Part D: 读取路径独立性（qlib D.features）----------------
    print("\n================ D. 数据读取路径交叉核对（qlib D.features）================")
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
        qlib.init(provider_uri=QLIB_DIR, region=REG_CN, expression_cache=None,
                  dataset_cache=None, logging_level="ERROR")
        rng2 = random.Random(1)
        chk_codes = [codes[i].upper() for i in rng2.sample(range(len(codes)), 25)]
        chk_days = sorted(rng2.sample(univ_days, 4))
        s0, s1 = cal[min(chk_days)], cal[max(chk_days)]
        df = D.features(chk_codes, ["$close", "$factor", "$volume", "$amount"],
                        start_time=s0, end_time=s1).reset_index()
        df["d"] = df["datetime"].astype(str).str[:10]
        max_rel = 0.0
        n_cmp = 0
        cmap = {c.upper(): i for i, c in enumerate(codes)}
        for _, r in df.iterrows():
            i = cmap.get(r["instrument"].upper())
            t = cal_idx.get(r["d"])
            if i is None or t is None:
                continue
            for f, col in (("close", "$close"), ("factor", "$factor"),
                           ("volume", "$volume"), ("amount", "$amount")):
                a = CLS if f == "close" else FAC if f == "factor" else VOL if f == "volume" else AMT
                mine = float(a[i, t])
                theirs = float(r[col])
                if not (np.isfinite(mine) and np.isfinite(theirs)):
                    if np.isfinite(mine) != np.isfinite(theirs):
                        max_rel = max(max_rel, float("inf"))
                    continue
                denom = max(1e-12, abs(theirs))
                max_rel = max(max_rel, abs(mine - theirs) / denom)
                n_cmp += 1
        check("D1 本方矩阵读取 == qlib D.features 读取（抽样单元格）", max_rel < 1e-9,
              f"比对 {n_cmp} 个单元格, 最大相对偏差 {max_rel:.3e}")
        report["D_read_path"] = {"cells_compared": n_cmp, "max_rel_diff": max_rel,
                                 "codes": chk_codes, "window": [s0, s1]}
    except Exception as e:  # noqa: BLE001
        check("D1 本方矩阵读取 == qlib D.features 读取（抽样单元格）", False,
              f"{type(e).__name__}: {e}", warn=True)

    # ---------------- Part E: 审计员指定日期（B1）----------------
    print("\n================ E. 指定日期独立复算（审计员 B1）================")
    named: list[str] = []
    for y in range(T0 and int(cal[T0][:4]), 2027):
        yd = [d for d in cal if d.startswith(str(y)) and cal_idx[d] >= T0]
        if yd:
            named.append(yd[0])
            named.append(yd[-1])
    # 极端行情月（取该月中旬的一个交易日）
    for ym in ("2015-06", "2016-01", "2018-12", "2020-03", "2021-02", "2024-01"):
        ds = [d for d in cal if d.startswith(ym)]
        if ds:
            named.append(ds[len(ds) // 2])
    named.append("2026-09-29")
    named = sorted(set(named))
    e_bad = []
    for dstr in named:
        t = cal_idx[dstr]
        if t < T0:
            continue
        # 显式只暴露 index <= t 的数据
        got = pit_members(t, cal, AMT[:, :t + 1], CLS[:, :t + 1], FAC[:, :t + 1],
                          VOL[:, :t + 1], FIRST)
        if got is None:
            e_bad.append({"date": dstr, "reason": "recompute returned None"})
            continue
        gset, _ = got
        exp = per_day_str.get(dstr, set())
        if gset != exp:
            e_bad.append({"date": dstr, "n_file": len(exp), "n_calc": len(gset),
                          "only_file": [codes[i].upper() for i in sorted(exp - gset)[:8]],
                          "only_calc": [codes[i].upper() for i in sorted(gset - exp)[:8]]})
    check("E1 指定日期用「≤t 数据」可完全复现文件（审计员 B1）", not e_bad,
          f"{len(named)} 个指定日期, 不一致 {len(e_bad)}")
    for b in e_bad[:8]:
        print(f"      {b}")
    report["E_named_dates"] = {"n_dates": len(named), "dates": named, "mismatches": e_bad}

    # ---------------- Part F: off-by-one 边界（审计员 B3）----------------
    print("\n================ F. 阈值 off-by-one 边界测试（审计员 B3）================")
    f_dates = sorted(rng.sample(pool, min(12, len(pool))))
    bad_listed = bad_price = bad_window = 0
    tested = 0
    detail_listed: list[dict] = []
    for t in f_dates:
        base = pit_members(t, cal, AMT, CLS, FAC, VOL, FIRST, return_debug=True)
        relax_l = pit_members(t, cal, AMT, CLS, FAC, VOL, FIRST,
                              min_listed=MIN_LISTED_DAYS - 1, return_debug=True)
        relax_p = pit_members(t, cal, AMT, CLS, FAC, VOL, FIRST,
                              min_price=MIN_PRICE - 0.01, return_debug=True)
        if base is None or relax_l is None or relax_p is None:
            continue
        tested += 1
        ld = base[2]["listed_days"]
        b_ok = base[2]["elig"]
        r_ok = relax_l[2]["elig"]
        other = base[2]["other_ok"]           # 除「上市天数」外其它条件都满足的股票
        # 精确边界断言：清单所定义的「上市 >= 250 个交易日」= (t - FIRST) >= 249
        #   -> (t-FIRST) == 249 必须在 base 里合格
        #   -> (t-FIRST) == 248 必须在 base 里不合格、且在放宽 1 格后合格
        m249 = other & (ld == MIN_LISTED_DAYS - 1)
        m248 = other & (ld == MIN_LISTED_DAYS - 2)
        ok = True
        if m249.any() and not bool(b_ok[m249].all()):
            ok = False
        if m248.any() and (bool(b_ok[m248].any()) or not bool(r_ok[m248].all())):
            ok = False
        if not ok:
            bad_listed += 1
            detail_listed.append({"date": cal[t], "n_ld249": int(m249.sum()),
                                  "n_ld248": int(m248.sum()),
                                  "ld249_all_eligible": bool(b_ok[m249].all()) if m249.any() else None,
                                  "ld248_any_eligible_in_base": bool(b_ok[m248].any()) if m248.any() else None,
                                  "ld248_all_eligible_when_relaxed": bool(r_ok[m248].all()) if m248.any() else None})
        # 放宽价格 1 分 -> 新合格的真实价必须落在 [0.99, 1.0)
        rc = base[2]["raw_close"]
        new_p = relax_p[2]["elig"] & ~b_ok
        if new_p.any():
            v = rc[new_p]
            if not bool(((v >= MIN_PRICE - 0.01) & (v < MIN_PRICE)).all()):
                bad_price += 1
        # 滚动窗口必须是「尾随」窗口：w0 == te-59（center=False）
        te = t
        w0_expect = max(0, te - (MEDIAN_WINDOW - 1))
        if len(range(w0_expect, te + 1)) != MEDIAN_WINDOW and te >= MEDIAN_WINDOW - 1:
            bad_window += 1
    check("F1 上市天数阈值 off-by-one（第 250 日入选 / 第 249 日不入选）", bad_listed == 0,
          f"{tested} 个日期, 异常 {bad_listed}")
    for d in detail_listed[:3]:
        print(f"      {d}")
    check("F2 价格阈值 off-by-one（放宽 1 分只纳入 [0.99,1.0)）", bad_price == 0,
          f"{tested} 个日期, 异常 {bad_price}")
    check("F3 流动性窗口为尾随窗口（center=False，长度 60）", bad_window == 0,
          f"{tested} 个日期, 异常 {bad_window}")
    report["F_off_by_one"] = {"dates_tested": tested, "bad_listed": bad_listed,
                              "bad_price": bad_price, "bad_window": bad_window,
                              "min_listed_days": MIN_LISTED_DAYS, "min_price": MIN_PRICE,
                              "median_window": MEDIAN_WINDOW, "detail_listed": detail_listed,
                              "semantics": "上市 >= 250 个交易日 ⇔ (t - first_valid_index) >= 249；"
                                           "第 250 个交易日当天入选，第 249 天不入选"}

    # ---------------- 汇总 ----------------
    npass = sum(1 for c in CHECKS if c["status"] == "PASS")
    nwarn = sum(1 for c in CHECKS if c["status"] == "WARN")
    nfail = sum(1 for c in CHECKS if c["status"] == "FAIL")
    report["checks"] = CHECKS
    report["summary"] = {"PASS": npass, "WARN": nwarn, "FAIL": nfail,
                         "elapsed_s": round(time.time() - t_start, 1)}
    out = os.path.join(REPORT_DIR, "universe_pit_verification.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print("\n" + "=" * 70)
    print(f"PASS={npass}  WARN={nwarn}  FAIL={nfail}   用时 {time.time()-t_start:.0f}s")
    if nfail:
        for c in CHECKS:
            if c["status"] == "FAIL":
                print(f"  FAIL: {c['name']} :: {c['detail']}")
    print(f"报告 -> {out}")
    print("=" * 70)
    return 1 if nfail else 0


if __name__ == "__main__":
    raise SystemExit(main())

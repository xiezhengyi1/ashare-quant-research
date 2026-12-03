# -*- coding: utf-8 -*-
"""生成时点内（point-in-time）流动性股票池 instruments/univ_liquid300.txt。

规则（严格只用 t 日及之前的数据，无任何未来信息）:
  对每个交易日 t：
    1) 剔除「上市不足 250 个交易日」的股票     -> t - first_valid_index >= 249
    2) 剔除「t 日停牌/无成交」的股票           -> close[t] 非 NaN 且 volume[t] > 0
    3) 剔除「t 日收盘价 < 1 元」的股票         -> close[t]/factor[t] >= 1.0
    4) 在剩余候选中，按「过去 60 个交易日中位成交额」升序，剔除最低的 30%
    5) 再按同一指标降序取前 300 名
  最后把每日名单合并成 qlib instruments 区间形式 `CODE\\tstart\\tend`（可多行）。

数据来源：完全由 data/qlib/cn_data_v2 的 bin 自洽计算（close/factor/volume/amount）。
输出：
  data/qlib/cn_data_v2/instruments/univ_liquid300.txt
  tools/dataset/reports/univ_liquid300_stats.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
REPORT_DIR = os.path.join(HERE, "reports")

TOP_N = 300
MIN_LISTED_DAYS = 250
MEDIAN_WINDOW = 60
DROP_BOTTOM_FRAC = 0.30
MIN_PRICE = 1.0
START_DATE = "2005-01-04"

# 数据集里除股票外还混有 6 条指数序列（SH000300/000852/000905/000906/000985、SZ399300），
# 必须从横截面股票池中剔除：SH 前缀且代码以 000 开头 = 沪市指数；SZ 前缀且以 399 开头 = 深市指数。
# 注意 SH000001 是上证指数，而 SZ000001 是平安银行 —— 必须按交易所前缀判断。
INDEX_CODES = {"SH000300", "SH000852", "SH000905", "SH000906", "SH000985", "SZ399300"}


def is_index_series(code_upper: str) -> bool:
    return code_upper in INDEX_CODES or code_upper.startswith("SH000") or code_upper.startswith("SZ399")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=START_DATE, help="股票池起始交易日")
    ap.add_argument("--out", default=os.path.join(QLIB_DIR, "instruments", "univ_liquid300.txt"))
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(REPORT_DIR, exist_ok=True)

    with open(os.path.join(QLIB_DIR, "calendars", "day.txt"), "r", encoding="utf-8") as f:
        cal = [x.strip() for x in f if x.strip()]
    m = len(cal)
    feat_dir = os.path.join(QLIB_DIR, "features")
    all_dirs = sorted(x for x in os.listdir(feat_dir) if os.path.isdir(os.path.join(feat_dir, x)))
    excluded = [c for c in all_dirs if is_index_series(c.upper())]
    codes = [c for c in all_dirs if not is_index_series(c.upper())]
    n = len(codes)
    print(f"日历 {m} 天 ({cal[0]}..{cal[-1]}), features 目录 {len(all_dirs)} 个")
    print(f"剔除指数序列 {len(excluded)} 个: {[c.upper() for c in excluded]}")
    print(f"实际股票池候选 {n} 只")

    AMT = np.full((n, m), np.nan, dtype=np.float32)
    CLS = np.full((n, m), np.nan, dtype=np.float32)
    FAC = np.full((n, m), np.nan, dtype=np.float32)
    VOL = np.full((n, m), np.nan, dtype=np.float32)
    FIRST = np.full(n, -1, dtype=np.int32)

    t_read = time.time()
    for i, code in enumerate(codes):
        cd = os.path.join(feat_dir, code)
        for field, M in (("amount", AMT), ("close", CLS), ("factor", FAC), ("volume", VOL)):
            p = os.path.join(cd, f"{field}.day.bin")
            if not os.path.exists(p):
                continue
            arr = np.fromfile(p, dtype="<f4")
            if arr.size < 2:
                continue
            s = int(arr[0])
            v = arr[1:]
            M[i, s:s + v.size] = v
        fin = np.flatnonzero(np.isfinite(CLS[i]))
        if fin.size:
            FIRST[i] = int(fin[0])
        if (i + 1) % 1500 == 0:
            print(f"  读取 {i+1}/{n} ({time.time()-t_read:.0f}s)", flush=True)
    print(f"bin 读取完成 {time.time()-t_read:.0f}s, 峰值内存约 "
          f"{4*n*m*4/1e9:.2f} GB")

    # 起始位置
    try:
        t_start = cal.index(args.start)
    except ValueError:
        t_start = next(i for i, d in enumerate(cal) if d >= args.start)
    print(f"股票池起始 {cal[t_start]} (idx {t_start}), 到 {cal[-1]}, 共 {m-t_start} 天")

    FAC_SAFE = np.where(np.isfinite(FAC) & (FAC > 0), FAC, np.nan)

    members_by_day: list[list[int]] = []
    sizes: list[int] = []
    n_cand: list[int] = []
    timing: list[float] = []
    for t in range(t_start, m):
        w0 = max(0, t - (MEDIAN_WINDOW - 1))
        med = np.nanmedian(AMT[:, w0:t + 1], axis=1)
        raw_close = CLS[:, t] / FAC_SAFE[:, t]
        elig = (np.isfinite(CLS[:, t]) & np.isfinite(VOL[:, t]) & (VOL[:, t] > 0)
                & np.isfinite(med) & (med > 0)
                & np.isfinite(raw_close) & (raw_close >= MIN_PRICE)
                & (FIRST >= 0) & ((t - FIRST) >= (MIN_LISTED_DAYS - 1)))
        cand = np.flatnonzero(elig)
        n_cand.append(int(cand.size))
        if cand.size == 0:
            members_by_day.append([])
            sizes.append(0)
            continue
        order = cand[np.argsort(med[cand], kind="stable")]     # 升序
        k = int(order.size * DROP_BOTTOM_FRAC)                  # 剔除最低 30%
        kept = order[k:]
        top = kept[np.argsort(-med[kept], kind="stable")][:TOP_N]
        members_by_day.append(sorted(int(x) for x in top))
        sizes.append(int(top.size))
        if (t - t_start) % 500 == 0:
            print(f"  t={t} {cal[t]} 候选={cand.size} 入选={top.size} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        timing.append(time.time() - t0)
    print(f"逐日筛选完成 {time.time()-t0:.0f}s")

    # ---- 合并成区间
    iv: dict[int, list[list[int]]] = defaultdict(list)
    cur: dict[int, list[int]] = {}
    for j, mem in enumerate(members_by_day):
        t = t_start + j
        ms = set(mem)
        for c in ms:
            if c not in cur:
                cur[c] = [t, t]
                iv[c].append(cur[c])
            else:
                cur[c][1] = t
        for c in list(cur):
            if c not in ms:
                del cur[c]

    lines: list[str] = []
    for c in sorted(iv):
        code = codes[c].upper()
        for s, e in iv[c]:
            lines.append(f"{code}\t{cal[s]}\t{cal[e]}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"写出 {args.out}: {len(lines)} 行, {len(iv)} 只股票出现过")

    # ---- 统计
    boards = defaultdict(int)
    for c in iv:
        code = codes[c].upper()
        p = code[2:5]
        if code.startswith("SH68"):
            boards["SH科创板"] += 1
        elif code.startswith("SZ30"):
            boards["SZ创业板"] += 1
        elif code.startswith("BJ"):
            boards["BJ北交所"] += 1
        elif code.startswith("SH6"):
            boards["SH主板"] += 1
        elif code.startswith("SZ0"):
            boards["SZ主板"] += 1
        else:
            boards["其他"] += 1
    per_year = defaultdict(list)
    for j, mem in enumerate(members_by_day):
        per_year[cal[t_start + j][:4]].append(len(mem))
    year_stats = {y: {"mean": round(float(np.mean(v)), 1), "min": min(v), "max": max(v),
                      "n_days": len(v)} for y, v in sorted(per_year.items())}
    print("\n年度平均入选数:")
    for y, s in year_stats.items():
        print(f"  {y}: mean={s['mean']:6.1f} min={s['min']:4d} max={s['max']:4d} ({s['n_days']}天)")

    stats = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": "data/qlib/cn_data_v2 bins (close/factor/volume/amount)",
        "rule": {
            "min_listed_trading_days": MIN_LISTED_DAYS,
            "exclude_suspended_or_no_volume_on_t": True,
            "min_close_yuan": MIN_PRICE,
            "median_amount_window": MEDIAN_WINDOW,
            "drop_bottom_median_amount_frac": DROP_BOTTOM_FRAC,
            "top_n": TOP_N,
            "lookahead": "无：t 日决策仅使用 index <= t 的数据",
        },
        "period": {"start": cal[t_start], "end": cal[-1], "n_days": m - t_start},
        "n_stocks_total": n,
        "n_stocks_ever_selected": len(iv),
        "n_interval_lines": len(lines),
        "board_distribution_of_selected": dict(boards),
        "daily_size": {"mean": round(float(np.mean(sizes)), 2), "min": int(np.min(sizes)),
                       "max": int(np.max(sizes)),
                       "n_days_lt_top_n": int(sum(1 for s in sizes if s < TOP_N)),
                       "n_days_zero": int(sum(1 for s in sizes if s == 0))},
        "candidates_per_day": {"mean": round(float(np.mean(n_cand)), 1),
                               "min": int(np.min(n_cand)), "max": int(np.max(n_cand))},
        "yearly": year_stats,
    }
    with open(os.path.join(REPORT_DIR, "univ_liquid300_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"\n统计 -> {os.path.join(REPORT_DIR, 'univ_liquid300_stats.json')}")
    print(f"出现过股票数 {len(iv)}, 每日 mean={stats['daily_size']['mean']} "
          f"min={stats['daily_size']['min']}, 不足300名的天数 {stats['daily_size']['n_days_lt_top_n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

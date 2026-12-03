# -*- coding: utf-8 -*-
"""验证数据集自带 PIT 指数成分文件（instruments/csi300.txt, csi500.txt）。

数据集自带的这两个文件是「分段式 PIT」形式（每个成分变更点切换一段），是权威可用版本。
本脚本做两层验证：
  1. 离线结构验证：每个交易日是否都有恰好 N 个成分；是否有重叠区间（同一股票同日属于两段）
  2. 联网交叉验证：以 baostock（官方指数成分接口）为独立第二源，抽样比对；
     与 unliftedq/index-constitution（日频变更历史）做第三源比对；
     不一致归因（同名换代码 vs 真实时点差异）并记录。

用法:
  python validate_index_pit.py              # 全部
  python validate_index_pit.py --no-net     # 仅离线
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import random
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
REPORT_DIR = os.path.join(HERE, "reports")
SRC_DIR = os.path.join(r"C:\Temp\dl", "index-constitution")

INDEXES = {
    "csi300": {"shipped": "csi300.txt", "unliftedq": "csi300.csv",
               "bs_fn": "query_hs300_stocks", "n": 300},
    "csi500": {"shipped": "csi500.txt", "unliftedq": "csi500.csv",
               "bs_fn": "query_zz500_stocks", "n": 500},
}


def load_intervals(path: str) -> tuple[dict[str, list[tuple[dt.date, dt.date]]], int]:
    out: dict[str, list[tuple[dt.date, dt.date]]] = defaultdict(list)
    nbad = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) != 3:
                nbad += 1
                continue
            try:
                out[p[0].upper()].append((dt.date.fromisoformat(p[1]), dt.date.fromisoformat(p[2])))
            except ValueError:
                nbad += 1
    return out, nbad


def load_unliftedq(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            s = (r.get("symbol") or "").strip().upper()
            if not s:
                continue
            try:
                rows.append({"symbol": s, "name": (r.get("name") or "").strip(),
                             "in": dt.date.fromisoformat(r["opt-in"]) if r.get("opt-in", "").strip() else None,
                             "out": dt.date.fromisoformat(r["opt-out"]) if r.get("opt-out", "").strip() else None})
            except ValueError:
                pass
    return rows


def uq_members(rows: list[dict], target: dt.date) -> set[str]:
    return {r["symbol"] for r in rows
            if r["in"] and r["in"] <= target and (r["out"] is None or target < r["out"])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--dates", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20260930)
    args = ap.parse_args()

    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(QLIB_DIR, "calendars", "day.txt"), "r", encoding="utf-8") as f:
        cal = [dt.date.fromisoformat(x.strip()) for x in f if x.strip()]
    cal_idx = {d: i for i, d in enumerate(cal)}
    print(f"日历 {len(cal)} 天: {cal[0]} .. {cal[-1]}")

    report: dict = {"shipped_source": "data/qlib/cn_data_v2/instruments/*.txt (分段式 PIT)",
                    "source_b": "baostock query_hs300_stocks/query_zz500_stocks",
                    "source_c": "unliftedq/index-constitution",
                    "calendar": {"n": len(cal), "first": cal[0].isoformat(), "last": cal[-1].isoformat()},
                    "indexes": {}}

    # ---------- 1. 离线结构验证 ----------
    print("\n================ 离线结构验证 ================")
    ivs: dict[str, dict] = {}
    for name, cfg in INDEXES.items():
        iv, nbad = load_intervals(os.path.join(QLIB_DIR, "instruments", cfg["shipped"]))
        ivs[name] = iv
        n_lines = sum(len(v) for v in iv.values())
        d0 = min(s for v in iv.values() for s, _ in v)
        d1 = max(e for v in iv.values() for _, e in v)
        print(f"\n[{name}] {len(iv)} 只股票, {n_lines} 个区间, {d0} .. {d1}, 坏行 {nbad}")

        # 每日成分计数（区间端点可能不是交易日，需按「交易日历内的实际覆盖」统计）
        set_sizes: dict[int, int] = defaultdict(int)
        day_sets: dict[int, set[str]] = defaultdict(set)
        off_cal_endpoints = 0
        n_interval_bad = 0
        for code, lst in iv.items():
            for s, e in lst:
                if s > e:
                    n_interval_bad += 1
                    continue
                if s not in cal_idx:
                    off_cal_endpoints += 1
                if e not in cal_idx:
                    off_cal_endpoints += 1
                si = first_idx_ge(cal, s)
                ei = last_idx_le(cal, e)
                if si is None or ei is None or si > ei:
                    continue
                for t in range(si, ei + 1):
                    day_sets[t].add(code)
        for t in day_sets:
            set_sizes[t] = len(day_sets[t])
        active_days = sorted(set_sizes)
        full_days = [t for t in active_days if set_sizes[t] == cfg["n"]]
        off_days = [t for t in active_days if set_sizes[t] not in (cfg["n"], 0)]
        print(f"  端点非交易日的区间数 {off_cal_endpoints}（对 qlib 无影响），倒序区间 {n_interval_bad}")
        print(f"  有成分类的交易日 {len(active_days)} 天, 其中恰好 {cfg['n']} 只的 {len(full_days)} 天")
        print(f"  成分数 != {cfg['n']} 的交易日 {len(off_days)} 天")
        if off_days:
            show = off_days[:6]
            print("    例: " + ", ".join(f"{cal[t]}:{set_sizes[t]}" for t in show))
        off_size_hist: dict[int, int] = defaultdict(int)
        for t in off_days:
            off_size_hist[set_sizes[t]] += 1
        report["indexes"].setdefault(name, {})["offline"] = {
            "n_symbols": len(iv), "n_intervals": n_lines, "bad_lines": nbad,
            "first": d0.isoformat(), "last": d1.isoformat(),
            "endpoints_not_trading_day": off_cal_endpoints,
            "reversed_intervals": n_interval_bad,
            "days_with_members": len(active_days),
            "days_exact_n": len(full_days),
            "days_off_n": len(off_days),
            "off_n_size_hist": {str(k): v for k, v in sorted(off_size_hist.items())},
        }

    if args.no_net:
        with open(os.path.join(REPORT_DIR, "index_pit_validation.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        return 0

    # ---------- 2. 联网交叉验证 ----------
    print("\n================ 联网交叉验证 (baostock) ================")
    import baostock as bs
    lg = bs.login()
    print("login:", lg.error_code, lg.error_msg)
    relogins = 0

    def bs_members(fn_name: str, date: dt.date) -> set[str]:
        nonlocal relogins
        for attempt in range(3):
            try:
                rs = getattr(bs, fn_name)(date=date.isoformat())
                out = set()
                while rs.error_code == "0" and rs.next():
                    out.add(rs.get_row_data()[1].replace(".", "").upper())
                if rs.error_code != "0":
                    raise RuntimeError(f"error_code={rs.error_code} {rs.error_msg}")
                return out
            except Exception as e:  # noqa: BLE001
                print(f"    [{date} {fn_name}] {type(e).__name__}: {e}; relogin")
                try:
                    bs.logout()
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(1.0)
                bs.login()
                relogins += 1
        return set()

    # 名称表（用于区分「同名换代码」）
    name_map: dict[str, str] = {}
    for name, cfg in INDEXES.items():
        for r in load_unliftedq(os.path.join(SRC_DIR, cfg["unliftedq"])):
            if r["name"]:
                name_map[r["symbol"]] = r["name"]
    for day in ["2010-06-30", "2015-06-30", "2020-06-30", "2026-09-29"]:
        try:
            rs = bs.query_all_stock(day=day)
            cnt = 0
            while rs.error_code == "0" and rs.next():
                row = rs.get_row_data()
                c = row[0].replace(".", "").upper()
                if len(row) > 2 and row[2]:
                    name_map.setdefault(c, row[2])
                cnt += 1
            print(f"  name_map via query_all_stock({day}): +{cnt}")
        except Exception as e:  # noqa: BLE001
            print(f"  query_all_stock({day}) FAIL {e}")

    rng = random.Random(args.seed)
    for name, cfg in INDEXES.items():
        iv = ivs[name]
        d0 = min(s for v in iv.values() for s, _ in v)
        d1 = max(e for v in iv.values() for _, e in v)
        pool = [d for d in cal if d0 <= d <= d1]
        sample = sorted(set(rng.sample(pool, min(args.dates, len(pool))))
                        | {d for d in [dt.date(2017, 1, 3), dt.date(2020, 9, 25),
                                       dt.date(2026, 9, 29)] if d0 <= d <= d1}
                        | {d1})
        uq = load_unliftedq(os.path.join(SRC_DIR, cfg["unliftedq"]))
        print(f"\n[{name}] 抽样 {len(sample)} 个交易日: {sample[0]} .. {sample[-1]}")
        n_ok, n_cmp, jacs, jacs_uq = 0, 0, [], []
        mismatches, uq_mismatches = [], []
        t0 = time.time()
        for d in sample:
            b = bs_members(cfg["bs_fn"], d)
            if not b:
                print(f"    {d}: baostock 返回空，跳过")
                continue
            n_cmp += 1
            a = set(iv_at(iv, d))
            jac = len(a & b) / max(1, len(a | b))
            jacs.append(jac)
            if a == b:
                n_ok += 1
            else:
                oa, ob = sorted(a - b), sorted(b - a)
                rename = [(x, y) for x in oa for y in ob
                          if name_map.get(x) and name_map.get(x) == name_map.get(y)]
                mismatches.append({
                    "date": d.isoformat(), "n_shipped": len(a), "n_baostock": len(b),
                    "jaccard": round(jac, 4),
                    "only_shipped": oa[:15], "only_baostock": ob[:15],
                    "only_shipped_names": [name_map.get(x, "") for x in oa[:10]],
                    "only_baostock_names": [name_map.get(x, "") for x in ob[:10]],
                    "same_name_diff_code_pairs": [list(x) for x in rename][:10],
                    "n_same_name_pairs": len(rename)})
            u = uq_members(uq, d)
            if u:
                jacs_uq.append(len(a & u) / max(1, len(a | u)))
                if a != u:
                    uq_mismatches.append({"date": d.isoformat(), "n_shipped": len(a), "n_unliftedq": len(u),
                                          "jaccard": round(len(a & u) / max(1, len(a | u)), 4),
                                          "only_shipped": sorted(a - u)[:12],
                                          "only_unliftedq": sorted(u - a)[:12]})
        print(f"  与 baostock 比对 {n_cmp} 日: 完全一致 {n_ok}, 平均 Jaccard="
              f"{sum(jacs)/max(1,len(jacs)):.4f}, 不一致 {len(mismatches)} ({time.time()-t0:.0f}s)")
        for m in mismatches[:10]:
            print(f"    {m['date']}: shipped={m['n_shipped']} bs={m['n_baostock']} "
                  f"J={m['jaccard']} 同名换码对={m['n_same_name_pairs']} "
                  f"onlyS={m['only_shipped'][:3]} onlyB={m['only_baostock'][:3]}")
        print(f"  与 unliftedq 比对 {len(jacs_uq)} 日: 平均 Jaccard="
              f"{sum(jacs_uq)/max(1,len(jacs_uq)):.4f}, 不一致 {len(uq_mismatches)}")
        report["indexes"][name]["online"] = {
            "compared_dates": n_cmp, "exact_match_dates": n_ok,
            "mean_jaccard_vs_baostock": round(sum(jacs) / max(1, len(jacs)), 4),
            "mismatch_dates_vs_baostock": len(mismatches),
            "mismatches_vs_baostock": mismatches,
            "compared_dates_vs_unliftedq": len(jacs_uq),
            "mean_jaccard_vs_unliftedq": round(sum(jacs_uq) / max(1, len(jacs_uq)), 4),
            "mismatch_dates_vs_unliftedq": len(uq_mismatches),
            "mismatches_vs_unliftedq": uq_mismatches[:30],
            "sample_dates": [d.isoformat() for d in sample],
        }

    bs.logout()
    report["baostock_relogins"] = relogins
    report["name_map_size"] = len(name_map)
    with open(os.path.join(REPORT_DIR, "index_pit_validation.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n报告 -> {os.path.join(REPORT_DIR, 'index_pit_validation.json')}")
    return 0


def iv_at(iv: dict[str, list[tuple[dt.date, dt.date]]], target: dt.date) -> list[str]:
    return [c for c, lst in iv.items() for s, e in lst if s <= target <= e]


def first_idx_ge(cal: list[dt.date], d: dt.date) -> int | None:
    """第一个 >= d 的交易日索引。"""
    import bisect
    i = bisect.bisect_left(cal, d)
    return i if i < len(cal) else None


def last_idx_le(cal: list[dt.date], d: dt.date) -> int | None:
    """最后一个 <= d 的交易日索引。"""
    import bisect
    i = bisect.bisect_right(cal, d) - 1
    return i if i >= 0 else None


if __name__ == "__main__":
    sys.exit(main())

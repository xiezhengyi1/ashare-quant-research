# -*- coding: utf-8 -*-
"""自检：重建的 PIT 指数成分文件（csi300_pit / csi500_pit / csi800_pit）是否满足
auditor 的 `experiments/audit/PIT_ACCEPTANCE.md` A1–A5 判据。

注意：本脚本是**自检**，不作为验收证据（验收由 auditor 独立执行）。
但它按同一套判据实现，便于在交付前提前暴露问题。

用法:
  python verify_index_pit.py                 # 全部
  python verify_index_pit.py --index csi300  # 单个指数
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
INST = os.path.join(QLIB_DIR, "instruments")
REPORT_DIR = os.path.join(HERE, "reports")
REBUILD_META = os.path.join(REPORT_DIR, "index_pit_rebuild.json")

# auditor 要求的探针偏移（交易日）
PROBE_OFFSETS = [-5, -2, -1, 0, 1, 2, 5]
# auditor 的 Jaccard 阈值
JAC_MEAN_MIN = 0.99
JAC_DAY_MIN = 0.98
COUNT_MIN, COUNT_MAX = 295, 305

CHECKS: list[dict] = []


def check(name, ok, detail="", warn=False):
    st = "PASS" if ok else ("WARN" if warn else "FAIL")
    CHECKS.append({"name": name, "status": st, "detail": detail})
    print(f"  [{'PASS' if ok else ('WARN' if warn else 'FAIL')}] {name}"
          + (f" :: {detail}" if detail else ""), flush=True)
    return ok


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_intervals(name: str):
    """加载**重建的** PIT 文件。name 用 csi300 / csi500 / csi800，实际读 <name>_pit.txt。

    注意：早期版本直接读 `<name>.txt`，那是**数据集自带的旧文件**（已知含前视），
    导致本脚本把旧文件的缺陷当成了自建文件的问题。必须带 `_pit` 后缀。
    """
    fname = f"{name}.txt" if name.endswith("_pit") else f"{name}_pit.txt"
    p = os.path.join(INST, fname)
    if not os.path.exists(p):
        return None, p
    iv: dict[str, list[tuple[str, str]]] = defaultdict(list)
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            q = line.rstrip("\n").split("\t")
            if len(q) == 3:
                iv[q[0]].append((q[1], q[2]))
    return iv, p


def members_on(iv, cal, cal_idx, day: str) -> set[str]:
    return {c for c, lst in iv.items() for s, e in lst if s <= day <= e}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="all")
    ap.add_argument("--no-net", action="store_true")
    ap.add_argument("--compare-shipped", action="store_true",
                    help="同时把旧的自带 csi300.txt 在同样探针上比对，复现 2021-06 前视")
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(REPORT_DIR, exist_ok=True)
    with open(os.path.join(QLIB_DIR, "calendars", "day.txt"), "r", encoding="utf-8") as f:
        cal = [x.strip() for x in f if x.strip()]
    cal_idx = {d: i for i, d in enumerate(cal)}
    print(f"日历 {len(cal)} 天: {cal[0]} .. {cal[-1]}")

    meta = json.load(open(REBUILD_META, encoding="utf-8")) if os.path.exists(REBUILD_META) else {}
    report: dict = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "criteria": "experiments/audit/PIT_ACCEPTANCE.md A1-A5",
                    "probe_offsets": PROBE_OFFSETS, "indexes": {}}

    todo = ["csi300", "csi500", "csi800"] if args.index == "all" else [args.index]

    # ---- 交付声明（auditor 要求：sha256 / 成分源 / 生效日约定 / 多段支持）----
    print("\n================ 交付声明 ================")
    decl = {"source": "baostock query_hs300_stocks / query_zz500_stocks",
            "effective_date_convention": "官方月中 —— 半年度调样生效日 = 第二个周五之后的第一个交易日；"
                                         "以 baostock 返回的 update_date 为准（这是官方生效日）",
            "interval_semantics": "闭区间 [start, end]，且 start/end 均为**交易日**（已 snap 到交易日历）",
            "multi_segment": "支持单只股票多段（进出多次），逐段独立成行",
            "files": {}}
    for nm in todo:
        iv, p = load_intervals(nm)
        if iv is None:
            print(f"  {nm}: 文件不存在 {p}")
            continue
        n_lines = sum(len(v) for v in iv.values())
        multi = sum(1 for v in iv.values() if len(v) > 1)
        sha = sha256_file(p)
        non_td = sum(1 for lst in iv.values() for s, e in lst
                     if s not in cal_idx or e not in cal_idx)
        decl["files"][nm] = {"path": p, "sha256": sha, "n_symbols": len(iv),
                             "n_lines": n_lines, "n_multi_segment_symbols": multi,
                             "endpoints_not_trading_day": non_td}
        print(f"  {nm}: {len(iv)} 只 / {n_lines} 行 / 多段股票 {multi} 只")
        print(f"        sha256 = {sha}")
    report["delivery_declaration"] = decl
    check("D0 区间端点全部落在交易日（交付语义声明）",
          all(v["endpoints_not_trading_day"] == 0 for v in decl["files"].values()),
          f"非交易日端点: " + ", ".join(f"{k}={v['endpoints_not_trading_day']}"
                                        for k, v in decl["files"].items()))
    check("D1 支持单只股票多段", any(v["n_multi_segment_symbols"] > 0
                                     for v in decl["files"].values()),
          ", ".join(f"{k}:{v['n_multi_segment_symbols']}" for k, v in decl["files"].items()))

    # ---- 构造探针日：覆盖全部调仓日的 ±5 交易日 ----
    print("\n================ A1 探针构造 ================")
    probes_by_index: dict[str, list[str]] = {}
    for nm in todo:
        segs = meta.get("indexes", {}).get(nm, {}).get("segments", [])
        # 调仓日 R = 每个段的 start（含第一段：它是数据覆盖起点，单独标注）
        Rs = [sg["change_trading_day"] for sg in segs if sg.get("change_trading_day")]
        probes: set[str] = set()
        for R in Rs:
            i = cal_idx.get(R)
            if i is None:
                continue
            for off in PROBE_OFFSETS:
                j = i + off
                if 0 <= j < len(cal):
                    probes.add(cal[j])
        # 每个自然年的首尾交易日
        for y in sorted({d[:4] for d in cal}):
            yd = [d for d in cal if d.startswith(y)]
            if yd:
                probes.add(yd[0])
                probes.add(yd[-1])
        if Rs:
            probes.add(Rs[0])
            probes.add(cal[-1])
        probes_by_index[nm] = sorted(probes)
        n_reb = len(Rs)
        print(f"  {nm}: 调仓段 {n_reb} 个, 探针日 {len(probes)} 个"
              f"（要求覆盖全部调仓日 × {len(PROBE_OFFSETS)} 个偏移）")
    report["A1_probes"] = {k: {"n_probes": len(v), "first": v[0], "last": v[-1]}
                           for k, v in probes_by_index.items()}
    check("A1 探针覆盖全部调仓日的 ±5 交易日（非抽样）",
          all(len(v) > 0 for v in probes_by_index.values()),
          ", ".join(f"{k}:{len(v)} 个探针日" for k, v in probes_by_index.items()))

    if args.no_net:
        report["checks"] = CHECKS
        json.dump(report, open(os.path.join(REPORT_DIR, "index_pit_selfcheck.json"), "w",
                               encoding="utf-8"), indent=2, ensure_ascii=False, default=str)
        print("\n[--no-net] 跳过联网比对")
        return 0

    # ---- 联网：逐个探针日与 baostock 比对 ----
    import baostock as bs
    lg = bs.login()
    print(f"\nbaostock login: {lg.error_code} {lg.error_msg}")
    FN = {"csi300": "query_hs300_stocks", "csi500": "query_zz500_stocks"}
    relogins = 0
    cache: dict[tuple[str, str], set[str]] = {}

    def bs_members(fn: str, day: str) -> set[str] | None:
        nonlocal relogins
        key = (fn, day)
        if key in cache:
            return cache[key]
        for attempt in range(3):
            try:
                rs = getattr(bs, fn)(date=day)
                out = set()
                while rs.error_code == "0" and rs.next():
                    out.add(rs.get_row_data()[1].replace(".", "").upper())
                if rs.error_code != "0":
                    raise RuntimeError(f"rc={rs.error_code}")
                cache[key] = out
                return out
            except Exception as e:  # noqa: BLE001
                print(f"    [{fn} {day}] {type(e).__name__}: {e}; relogin")
                try:
                    bs.logout()
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(1.0)
                bs.login()
                relogins += 1
        cache[key] = set()
        return set()

    # csi800 由 hs300 ∪ zz500 合成，用同一查询合成对照集
    def bs_members800(day: str) -> set[str] | None:
        a, b = bs_members("query_hs300_stocks", day), bs_members("query_zz500_stocks", day)
        if a is None or b is None:
            return None
        return set(a) | set(b)

    for nm in todo:
        iv, p = load_intervals(nm)
        if iv is None:
            continue
        probes = probes_by_index[nm]
        print(f"\n================ {nm} 探针比对（{len(probes)} 日）================")
        segs = meta.get("indexes", {}).get(nm, {}).get("segments", [])
        Rs = {sg["change_trading_day"] for sg in segs if sg.get("change_trading_day")}
        jacs: list[tuple[str, float, int, int]] = []
        empties: list[str] = []
        mismatch_detail: list[dict] = []
        t0 = time.time()
        for i, day in enumerate(probes):
            bset = bs_members800(day) if nm == "csi800" else bs_members(FN[nm], day)
            if not bset:
                empties.append(day)
                continue
            aset = members_on(iv, cal, cal_idx, day)
            j = len(aset & bset) / max(1, len(aset | bset))
            jacs.append((day, j, len(aset), len(bset)))
            if j < 1.0 and len(mismatch_detail) < 25:
                mismatch_detail.append({"date": day, "jaccard": round(j, 6),
                                        "n_self": len(aset), "n_bs": len(bset),
                                        "only_self": sorted(aset - bset)[:8],
                                        "only_bs": sorted(bset - aset)[:8],
                                        "is_rebalance_day": day in Rs})
            if (i + 1) % 60 == 0:
                print(f"    {i+1}/{len(probes)} ({time.time()-t0:.0f}s)", flush=True)
        if not jacs:
            check(f"A2[{nm}] 有可比对的探针日", False, "全部探针 baostock 返回空")
            continue
        vals = [j for _, j, _, _ in jacs]
        mean_j = sum(vals) / len(vals)
        min_j = min(vals)
        min_day = min(jacs, key=lambda x: x[1])[0]
        # 边界日（R、R±1）必须 Jaccard = 1.0
        boundary = [(d, j) for d, j, _, _ in jacs
                    if d in Rs or (cal_idx.get(d) is not None and
                                   any(cal[cal_idx[d] + o] in Rs for o in (-1, 1)
                                       if 0 <= cal_idx[d] + o < len(cal)))]
        b_bad = [(d, j) for d, j in boundary if j < 1.0 - 1e-12]
        counts_ok = all(COUNT_MIN <= n <= COUNT_MAX for _, _, n, _ in jacs)
        print(f"  比对 {len(jacs)} 日: 平均 Jaccard={mean_j:.6f}, 最低={min_j:.6f} ({min_day})")
        print(f"  边界日 {len(boundary)} 个, 其中 Jaccard<1.0 的 {len(b_bad)} 个")
        print(f"  自我侧每日成分数范围 [{min(n for _,_,n,_ in jacs)}, "
              f"{max(n for _,_,n,_ in jacs)}]  (要求 {COUNT_MIN}~{COUNT_MAX})")
        if empties:
            print(f"  baostock 返回空的探针日 {len(empties)} 个（单独记录，未静默跳过）: "
                  f"{empties[:5]}")
        check(f"A2[{nm}] 平均 Jaccard >= {JAC_MEAN_MIN}", mean_j >= JAC_MEAN_MIN,
              f"{mean_j:.6f}")
        check(f"A2[{nm}] 最低单日 Jaccard >= {JAC_DAY_MIN}", min_j >= JAC_DAY_MIN,
              f"{min_j:.6f} @ {min_day}")
        check(f"A2[{nm}] 边界日（R、R±1）Jaccard = 1.0", not b_bad,
              f"{len(b_bad)} 个边界日不精确: {b_bad[:5]}")
        check(f"A2[{nm}] 每日成分数在 [{COUNT_MIN},{COUNT_MAX}]", counts_ok,
              f"范围 [{min(n for _,_,n,_ in jacs)}, {max(n for _,_,n,_ in jacs)}]")

        # ---- A4: PIT 语义 —— R-1 与 R 必须不同；R-5..R-1 相同；R..R+5 相同 ----
        # 注意：第一段其实不是调仓，而是**数据覆盖起点**（baostock 无更早数据），
        # 它之前没有名单可比，因此 A4 跳过它并单独说明。
        Rs_sorted = sorted(Rs)
        coverage_start = Rs_sorted[0] if Rs_sorted else None
        a4_bad = []
        n_a4_skipped = 0
        for R in Rs_sorted:
            if R == coverage_start:
                n_a4_skipped += 1
                continue
            i = cal_idx.get(R)
            if i is None or i - 5 < 0 or i + 5 >= len(cal):
                continue
            at_R = members_on(iv, cal, cal_idx, R)
            at_Rm1 = members_on(iv, cal, cal_idx, cal[i - 1])
            pre = [members_on(iv, cal, cal_idx, cal[i + o]) for o in (-5, -4, -3, -2, -1)]
            post = [members_on(iv, cal, cal_idx, cal[i + o]) for o in (0, 1, 2, 3, 4, 5)]
            same_pre = all(s == at_Rm1 for s in pre)
            same_post = all(s == at_R for s in post)
            changed = at_Rm1 != at_R
            if not (changed and same_pre and same_post):
                a4_bad.append({"R": R, "changed_at_R": changed, "pre_stable": same_pre,
                               "post_stable": same_post,
                               "n_R": len(at_R), "n_Rm1": len(at_Rm1)})
        check(f"A4[{nm}] 每个调仓日 R: 名单在 R 切换、R-5..R-1 稳定、R..R+5 稳定",
              not a4_bad,
              f"{len(Rs_sorted)} 个变更日（跳过数据覆盖起点 {coverage_start}）, "
              f"异常 {len(a4_bad)} {a4_bad[:3]}")

        report["indexes"][nm] = {
            "file": p, "sha256": decl["files"][nm]["sha256"],
            "n_probes": len(probes), "n_compared": len(jacs),
            "mean_jaccard": round(mean_j, 6), "min_jaccard": round(min_j, 6),
            "min_jaccard_date": min_day,
            "n_boundary_probes": len(boundary), "n_boundary_not_exact": len(b_bad),
            "count_range": [min(n for _, _, n, _ in jacs), max(n for _, _, n, _ in jacs)],
            "empty_probe_dates": empties,
            "mismatch_detail": mismatch_detail,
            "A4_bad_rebalances": a4_bad,
            "n_rebalances": len(Rs),
            "change_dates": sorted(Rs),
        }

    bs.logout()

    # ---- A5: 回归（不得重现旧文件缺陷）----
    print("\n================ A5 回归测试 ================")
    iv300, _ = load_intervals("csi300")
    if iv300 is not None:
        d = "2021-06-30"
        bs_set = bs_members("query_hs300_stocks", d)
        mine = members_on(iv300, cal, cal_idx, d)
        if bs_set:
            j = len(mine & bs_set) / max(1, len(mine | bs_set))
            check("A5-1 2021-06-30 与 baostock Jaccard = 1.0（不重现前视）", abs(j - 1.0) < 1e-12,
                  f"Jaccard={j:.6f}, 差异 {len(mine ^ bs_set)} 只")
            # 对照：旧自带文件
            rep_old = None
            shipped = os.path.join(INST, "csi300.txt")
            if os.path.exists(shipped):
                sold = defaultdict(list)
                with open(shipped, encoding="utf-8") as f:
                    for line in f:
                        q = line.rstrip("\n").split("\t")
                        if len(q) == 3:
                            sold[q[0]].append((q[1], q[2]))
                so = members_on(sold, cal, cal_idx, d)
                jo = len(so & bs_set) / max(1, len(so | bs_set))
                rep_old = {"jaccard": round(jo, 6), "n_only_shipped": len(so - bs_set),
                           "n_self": len(so), "n_bs": len(bs_set)}
                check("A5-2 [对照] 旧自带 csi300.txt 在 2021-06-30 确有前视（Jaccard<1）",
                      jo < 1.0, f"Jaccard={jo:.6f}, 旧文件独有 {len(so - bs_set)} 只")
            report["A5_regression"] = {"2021-06-30_self_jaccard": round(j, 6),
                                       "2021-06-30_shipped_comparison": rep_old}
    # 每日成分数 = 标称值（不重现 2009 年末 298 只）
    if iv300 is not None:
        sizes = defaultdict(int)
        for c, lst in iv300.items():
            for s, e in lst:
                si, ei = cal_idx.get(s), cal_idx.get(e)
                if si is None or ei is None:
                    continue
                for t in range(si, ei + 1):
                    sizes[cal[t]] += 1
        off = {k: v for k, v in sizes.items() if v != 300}
        check("A5-3 每个交易日成分数 == 300（不重现 2009 年末 298 只）", not off,
              f"偏离天数 {len(off)} {list(off.items())[:5]}")

    # ---- A3: 第二源交叉验证（独立于 baostock）----
    print("\n================ A3 第二源交叉验证 ================")
    a3: dict = {}

    # 源①: 东方财富 RPT_INDEX_COMPONENT —— 只提供**当前**成分快照（无日期列），
    #        因此只能在末端日做一次精确比对，作为"当前名单"的独立确认。
    try:
        import requests
        Hh = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
              "Referer": "https://data.eastmoney.com/"}
        em_ok = {}
        for idx_code, nm in (("000300", "csi300"), ("000905", "csi500")):
            if nm not in todo:
                continue
            r = requests.get("https://datacenter-web.eastmoney.com/api/data/v1/get",
                             params={"reportName": "RPT_INDEX_COMPONENT", "columns": "ALL",
                                     "pageNumber": 1, "pageSize": 1000, "source": "WEB",
                                     "client": "WEB", "filter": f'(INDEX_CODE="{idx_code}")'},
                             headers=Hh, timeout=30)
            j = r.json()
            if not j.get("success"):
                print(f"  [EM {nm}] success=false {j.get('message')}")
                continue

            def to_qlib_code(c6: str) -> str:
                if c6.startswith(("60", "68")):
                    return "SH" + c6
                if c6.startswith(("00", "30")):
                    return "SZ" + c6
                return "BJ" + c6

            emset = {to_qlib_code(x["SECURITY_CODE"]) for x in j["result"]["data"]}
            iv, _ = load_intervals(nm)
            mine = members_on(iv, cal, cal_idx, cal[-1])
            bs_set = bs_members800(cal[-1]) if nm == "csi800" else bs_members(FN[nm], cal[-1])
            j_em = len(mine & emset) / max(1, len(mine | emset))
            em_ok[nm] = {"n_em": len(emset), "n_self": len(mine), "n_baostock": len(bs_set),
                         "jaccard_self_vs_em": round(j_em, 6),
                         "only_self": sorted(mine - emset)[:10],
                         "only_em": sorted(emset - mine)[:10],
                         "date": cal[-1], "note": "EM RPT_INDEX_COMPONENT 仅当前快照，无历史"}
            print(f"  [EM {nm} @ {cal[-1]}] EM={len(emset)} 自建={len(mine)} "
                  f"baostock={len(bs_set)}  Jaccard={j_em:.6f}")
        a3["em_snapshot"] = em_ok
        if em_ok:
            worst = min(v["jaccard_self_vs_em"] for v in em_ok.values())
            check("A3-1 东财当前成分快照与自建文件一致（Jaccard >= 0.95）", worst >= 0.95,
                  f"最低 {worst:.6f}（{ {k: v['jaccard_self_vs_em'] for k, v in em_ok.items()} }）")
    except Exception as e:  # noqa: BLE001
        check("A3-1 东财当前成分快照交叉", False, f"{type(e).__name__}: {e}", warn=True)

    # 源②: unliftedq/index-constitution（独立数据商，官方月中约定）—— 历史区间
    UQ = os.path.join(r"C:\Temp\dl", "index-constitution", "csi300.csv")
    if os.path.exists(UQ) and "csi300" in todo:
        import csv as _csv
        uq_rows = []
        with open(UQ, "r", encoding="utf-8-sig", newline="") as f:
            for r in _csv.DictReader(f):
                s = (r.get("symbol") or "").strip().upper()
                if s:
                    uq_rows.append((s, (r.get("opt-in") or "").strip(),
                                    (r.get("opt-out") or "").strip()))

        def uq_members(day: str) -> set[str]:
            return {s for s, i, o in uq_rows if i and i <= day and (not o or day < o)}

        iv300, _ = load_intervals("csi300")
        uq_jac, uq_detail = [], []
        for day in probes_by_index.get("csi300", []):
            bset = bs_members("query_hs300_stocks", day)
            if not bset:
                continue
            u = uq_members(day)
            if not u:
                continue
            j = len(u & bset) / max(1, len(u | bset))
            uq_jac.append((day, j))
            if j < 0.99 and len(uq_detail) < 20:
                uq_detail.append({"date": day, "jaccard": round(j, 6),
                                  "n_uq": len(u), "n_baostock": len(bset),
                                  "only_uq": sorted(u - bset)[:8],
                                  "only_baostock": sorted(bset - u)[:8],
                                  "is_rebalance_day": day in {sg["change_trading_day"] for sg in
                                                              meta.get("indexes", {})
                                                              .get("csi300", {}).get("segments", [])}})
        if uq_jac:
            mean_uq = sum(j for _, j in uq_jac) / len(uq_jac)
            min_uq = min(j for _, j in uq_jac)
            print(f"  [unliftedq csi300] 与 baostock 比对 {len(uq_jac)} 个探针日: "
                  f"平均 Jaccard={mean_uq:.6f}, 最低={min_uq:.6f}")
            for d in uq_detail[:6]:
                print(f"      {d['date']} J={d['jaccard']} 边界日={d['is_rebalance_day']} "
                      f"only_uq={d['only_uq'][:3]} only_bs={d['only_baostock'][:3]}")
            check("A3-2 unliftedq csi300 与 baostock 在探针日 Jaccard >= 0.95",
                  mean_uq >= 0.95, f"平均 {mean_uq:.6f}, 最低 {min_uq:.6f}")
            a3["unliftedq_csi300"] = {"n_probes": len(uq_jac), "mean_jaccard": round(mean_uq, 6),
                                      "min_jaccard": round(min_uq, 6), "detail": uq_detail}
    else:
        check("A3-2 unliftedq csi300 第二源交叉", False, f"源文件缺失 {UQ}", warn=True)
    report["A3_second_source"] = a3

    npass = sum(1 for c in CHECKS if c["status"] == "PASS")
    nwarn = sum(1 for c in CHECKS if c["status"] == "WARN")
    nfail = sum(1 for c in CHECKS if c["status"] == "FAIL")
    report["checks"] = CHECKS
    report["summary"] = {"PASS": npass, "WARN": nwarn, "FAIL": nfail,
                         "elapsed_s": round(time.time() - t_start, 1),
                         "baostock_relogins": relogins}
    out = os.path.join(REPORT_DIR, "index_pit_selfcheck.json")
    json.dump(report, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=str)
    print("\n" + "=" * 70)
    print(f"PASS={npass}  WARN={nwarn}  FAIL={nfail}   用时 {time.time()-t_start:.0f}s")
    for c in CHECKS:
        if c["status"] != "PASS":
            print(f"  {c['status']}: {c['name']} :: {c['detail']}")
    print(f"报告 -> {out}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())

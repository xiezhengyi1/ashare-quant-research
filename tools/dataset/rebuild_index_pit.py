# -*- coding: utf-8 -*-
"""用 baostock 重建 PIT 指数成分文件（csi300 / csi500 / csi800）。

## 为什么重建
数据集自带的 `csi300.txt` 含前视：2021-06-30 用了官方到 2021-08-02 才生效的名单
（提前 23 个交易日、涉及 25/300 = 8.3% 的成分）。且偏差方向混合（多数滞后 6–11 日，
2021-06 反向领先 23 日），无法用单一约定解释。→ 改为从 baostock 重建。

## 方法
1. 取 baostock 交易日历。
2. **按周扫描**：每周最后一个交易日查一次 `query_hs300_stocks / query_zz500_stocks`。
   返回 3 列 `[update_date, code, name]` —— `update_date` 是该名单的**官方生效日**。
   记录 (查询日, update_date, 成分集合)。
3. 相邻扫描结果不同 → 在该区间内**二分定位**到精确的首个生效交易日。
4. 按更新日分段，每段内成分恒定；区间端点一律取**交易日**。
5. csi800 = hs300 ∪ zz500（baostock 无 zz800 接口）。

## 产物
  data/qlib/cn_data_v2/instruments/csi300_pit.txt
  data/qlib/cn_data_v2/instruments/csi500_pit.txt
  data/qlib/cn_data_v2/instruments/csi800_pit.txt
  tools/dataset/reports/bs_index_scan.json     原始扫描（可复现，含 update_date 证据）
  tools/dataset/reports/index_pit_rebuild.json 构建元数据与每段来源

用法:
  python rebuild_index_pit.py --scan      # 联网扫描 + 二分定位 + 写文件
  python rebuild_index_pit.py --offline   # 用已有扫描重建
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
REPORT_DIR = os.path.join(HERE, "reports")
SCAN_PATH = os.path.join(REPORT_DIR, "bs_index_scan.json")
OUT_META = os.path.join(REPORT_DIR, "index_pit_rebuild.json")

INDEXES = {
    # coverage_start: baostock 该指数成分接口的**最早可用日期**（实测 2005 年及 2006H1 为空）
    "csi300": {"bs_fn": "query_hs300_stocks", "n": 300, "start": "2004-01-05",
               "coverage_start": "2006-01-04"},
    "csi500": {"bs_fn": "query_zz500_stocks", "n": 500, "start": "2006-01-04",
               "coverage_start": "2007-06-29"},
}
LAST_DAY = "2026-09-29"


# ------------------------------------------------------------------ baostock 封装

class BS:
    def __init__(self):
        import baostock as bs
        self._bs = bs
        self.n_q = 0
        self.n_relogin = 0
        self.errors: list[str] = []

    def login(self):
        lg = self._bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"baostock login failed: {lg.error_msg}")

    def relogin(self):
        try:
            self._bs.logout()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.0)
        self.login()
        self.n_relogin += 1

    def members(self, fn_name: str, date: str) -> tuple[frozenset, str, dict]:
        """返回 (成分CODE集合, update_date, {code: name})"""
        for attempt in range(3):
            try:
                rs = getattr(self._bs, fn_name)(date=date)
                codes, names, upd = set(), {}, ""
                while rs.error_code == "0" and rs.next():
                    row = rs.get_row_data()          # [updateDate, code, name]
                    codes.add(row[1].replace(".", "").upper())
                    if len(row) > 2:
                        names[row[1].replace(".", "").upper()] = row[2]
                    upd = max(upd, row[0])
                self.n_q += 1
                if rs.error_code != "0":
                    raise RuntimeError(f"error_code={rs.error_code} {rs.error_msg}")
                return frozenset(codes), upd, names
            except Exception as e:  # noqa: BLE001
                msg = f"{fn_name}({date}) {type(e).__name__}: {e}"
                if attempt < 2:
                    self.relogin()
                else:
                    self.errors.append(msg)
                    return frozenset(), "", {}
        return frozenset(), "", {}

    def trade_days(self, start: str, end: str) -> list[str]:
        rs = self._bs.query_trade_dates(start_date=start, end_date=end)
        out = []
        while rs.error_code == "0" and rs.next():
            r = rs.get_row_data()
            if r[1] == "1":
                out.append(r[0])
        return out

    def logout(self):
        try:
            self._bs.logout()
        except Exception:  # noqa: BLE001
            pass


def weekly_last_trading_days(cal: list[str], start: str) -> list[str]:
    """每周最后一个交易日（ISO 周）。"""
    by_week: dict[tuple[int, int], str] = {}
    for d in cal:
        if d < start:
            continue
        y, w, _ = dt.date.fromisoformat(d).isocalendar()
        by_week[(y, w)] = d          # 日历升序 -> 最后出现即当周最后交易日
    return [by_week[k] for k in sorted(by_week)]


# ------------------------------------------------------------------ 扫描

def do_scan(bs: BS, cal: list[str], max_samples: int | None = None,
            since: str | None = None) -> dict:
    out = {"scanned_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "indexes": {}}
    for name, cfg in INDEXES.items():
        samples = weekly_last_trading_days(cal, since or cfg["start"])
        if max_samples:
            samples = samples[:max_samples]
        print(f"\n[{name}] 周扫描 {len(samples)} 个采样日: {samples[0]} .. {samples[-1]}", flush=True)
        recs = []
        names_all: dict[str, str] = {}
        t0 = time.time()
        empty = 0
        for i, d in enumerate(samples):
            s, upd, names = bs.members(cfg["bs_fn"], d)
            if not s:
                empty += 1
            else:
                names_all.update(names)
            recs.append({"date": d, "update_date": upd, "codes": sorted(s)})
            if (i + 1) % 100 == 0:
                print(f"    {i+1}/{len(samples)} ({time.time()-t0:.0f}s, 空={empty}, "
                      f"relogin={bs.n_relogin})", flush=True)
        out["indexes"][name] = {"records": recs, "names": names_all,
                                "n_samples": len(samples), "n_empty": empty}
        print(f"  [{name}] 扫描完成 {len(samples)} 采样, 空 {empty}, 耗时 {time.time()-t0:.0f}s",
              flush=True)
    return out


# ------------------------------------------------------------------ 二分定位 + 构建

def build_segments(bs: BS | None, name: str, cfg: dict, recs: list[dict], cal: list[str],
                   cache: dict) -> list[dict]:
    """把周扫描记录转成「更新日分段」，并对每次变更二分定位到首个生效交易日。"""
    cal_idx = {d: i for i, d in enumerate(cal)}
    fetch = cache.setdefault(name, {})

    def get(d: str):
        if d not in fetch:
            if bs is None:
                return None
            s, upd, _ = bs.members(cfg["bs_fn"], d)
            fetch[d] = {"codes": s, "update_date": upd}
        return fetch[d]

    # 1) 按**成分集合是否变化**分段。
    #    ⚠️ 不能按 update_date 分段：实测 baostock 的 update_date 恒为一个周一
    #    （csi300 1058/1058、csi500 1008/1008 全是 Mon），且 92% 情况下等于
    #    「查询日当周的周一」⇒ 它只是**周度数据刷新戳**，不是指数名单生效日。
    #    按它分段会得到 978 个假分段，而真实成分变更只有 ~67 次。
    segs: list[dict] = []
    for r in recs:
        if not r["codes"]:
            continue
        if segs and segs[-1]["codes"] == r["codes"]:
            segs[-1]["last_scan"] = r["date"]
            segs[-1]["update_dates"].add(r["update_date"])
        else:
            segs.append({"codes": list(r["codes"]), "first_scan": r["date"],
                         "last_scan": r["date"], "update_dates": {r["update_date"]}})
    n_raw = sum(1 for r in recs if r["codes"])
    print(f"  [{name}] 成分集合分段 {len(segs)} 段（原始非空采样 {n_raw} 个）")

    # 2) 二分定位每个分段的精确起始交易日
    n_binsearch = 0
    first_cov = cfg.get("coverage_start")
    for i, sg in enumerate(segs):
        if i == 0:
            sg["start"] = first_cov or sg["first_scan"]
            sg["binsearch_span"] = None
            continue
        prev = segs[i - 1]
        lo = cal_idx[prev["last_scan"]]        # prev 的 last_scan 仍是旧名单
        hi = cal_idx[sg["first_scan"]]         # first_scan 已是新名单
        target = set(sg["codes"])
        a, b = lo, hi
        while a < b:
            mid = (a + b) // 2
            g = get(cal[mid])
            n_binsearch += 1
            if g is not None and g["codes"] == target:
                b = mid
            else:
                a = mid + 1
        sg["start"] = cal[a]
        sg["binsearch_span"] = [cal[lo], cal[hi]]
    print(f"  [{name}] 二分定位 {n_binsearch} 次查询")

    # 3) 分段结束日 = 下一段 start 的前一个交易日
    for i, sg in enumerate(segs):
        if i + 1 < len(segs):
            nxt = cal_idx[segs[i + 1]["start"]]
            sg["end"] = cal[nxt - 1] if nxt > 0 else sg["start"]
        else:
            sg["end"] = LAST_DAY
    return segs


def segments_to_intervals(segs: list[dict]) -> dict[str, list[list[str]]]:
    """每个分段对每只在场股票产出一个区间；是否相邻合并交给调用方按交易日历精确判断。

    注意：这里**不能**做任何"宽松合并"，否则会把中间的空档一起吞掉。
    """
    iv: dict[str, list[list[str]]] = defaultdict(list)
    for sg in segs:
        for c in sg["codes"]:
            iv[c].append([sg["start"], sg["end"]])
    return {c: v for c, v in iv.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--index", default="all", help="csi300 / csi500 / all")
    ap.add_argument("--max-samples", type=int, default=None, help="冒烟测试：每个指数只扫前 N 个采样日")
    ap.add_argument("--since", default=None, help="只扫该日期之后（冒烟测试用）")
    ap.add_argument("--dry-run", action="store_true", help="只扫描+构建，不写 instruments 文件")
    args = ap.parse_args()
    if not args.scan:
        args.offline = True

    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(os.path.join(QLIB_DIR, "instruments"), exist_ok=True)
    bs = None
    if args.scan:
        bs = BS()
        bs.login()
        cal = bs.trade_days("2004-01-02", LAST_DAY)
        print(f"baostock 交易日 {len(cal)}: {cal[0]} .. {cal[-1]}")
        scanned = do_scan(bs, cal, max_samples=args.max_samples, since=args.since)
        scanned["calendar"] = cal
        with open(SCAN_PATH, "w", encoding="utf-8") as f:
            json.dump(scanned, f, ensure_ascii=False)
        print(f"\n扫描已保存 -> {SCAN_PATH}")
    else:
        with open(SCAN_PATH, "r", encoding="utf-8") as f:
            scanned = json.load(f)
        cal = scanned["calendar"]
        print(f"读取已有扫描: {SCAN_PATH}（{scanned.get('scanned_at')}）")
        # 离线模式下二分定位需要额外查询，这里恢复 bs 连接
        bs = BS()
        bs.login()

    names = args.index
    todo = list(INDEXES) if names == "all" else [names]
    all_segs: dict[str, list[dict]] = {}
    all_names: dict[str, dict] = {}
    cache: dict = {}
    for name in todo:
        cfg = INDEXES[name]
        recs = scanned["indexes"][name]["records"]
        all_names[name] = scanned["indexes"][name].get("names", {})
        print(f"\n================ {name} ================")
        all_segs[name] = build_segments(bs, name, cfg, recs, cal, cache)

    # ---- csi800 = hs300 ∪ zz500
    if "csi800" not in todo and names == "all" and "csi300" in all_segs and "csi500" in all_segs:
        # 用「按更新日切分的并集」：把两套分段的边界合并后逐段取并集
        bounds = sorted({sg["start"] for sg in all_segs["csi300"]} |
                        {sg["start"] for sg in all_segs["csi500"]})
        ci = {d: i for i, d in enumerate(cal)}
        segs800 = []
        for i, b in enumerate(bounds):
            end = cal[ci[bounds[i + 1]] - 1] if i + 1 < len(bounds) else LAST_DAY
            def codes_at(segs, day):
                for sg in segs:
                    if sg["start"] <= day <= sg["end"]:
                        return set(sg["codes"])
                return set()
            cc = codes_at(all_segs["csi300"], b) | codes_at(all_segs["csi500"], b)
            segs800.append({"start": b, "end": end, "codes": sorted(cc),
                            "update_dates": {"(synthetic)"},
                            "synthetic": "hs300 ∪ zz500"})
        all_segs["csi800"] = segs800
        print(f"\n================ csi800 ================")
        print(f"  合成自 hs300 ∪ zz500，{len(segs800)} 段")

    # ---- 写文件
    meta: dict = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "source": "baostock query_hs300_stocks / query_zz500_stocks",
                  "note": "update_date 为官方生效日；区间端点一律取交易日；"
                          "csi800 = hs300 ∪ zz500（baostock 无 zz800 接口）",
                  "indexes": {}}
    for name, segs in all_segs.items():
        intervals = segments_to_intervals(segs)
        # 精确合并：若前一段 end 的下一交易日 == 当前 start，则视为连续
        ci = {d: i for i, d in enumerate(cal)}
        merged: dict[str, list[list[str]]] = {}
        for c, lst in intervals.items():
            lst = sorted(lst)
            out = [list(lst[0])]
            for s, e in lst[1:]:
                prev_end_i = ci.get(out[-1][1])
                if prev_end_i is not None and ci.get(s) == prev_end_i + 1:
                    out[-1][1] = e
                else:
                    out.append([s, e])
            merged[c] = out
        lines = []
        for c in sorted(merged):
            for s, e in merged[c]:
                lines.append(f"{c}\t{s}\t{e}")
        outp = os.path.join(QLIB_DIR, "instruments", f"{name}_pit.txt")
        if args.dry_run:
            print(f"  [dry-run] 跳过写出 {outp}")
        else:
            with open(outp, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(lines) + "\n")
            print(f"  写出 {outp}: {len(lines)} 行, {len(merged)} 只股票, {len(segs)} 段")
        meta["indexes"][name] = {
            "n_segments": len(segs), "n_symbols": len(merged), "n_lines": len(lines),
            "coverage_start": cfg.get("coverage_start") if name in INDEXES else
                              (segs[0]["start"] if segs else None),
            "coverage_note": ("baostock 成分接口最早可用日期；2005 年及更早无数据，"
                              "主池自该日起可用（不静默留空）"),
            "first_segment_start": segs[0]["start"] if segs else None,
            "last_segment_end": segs[-1]["end"] if segs else None,
            "segments": [{"change_trading_day": sg["start"], "end": sg["end"],
                          "n_codes": len(sg["codes"]),
                          "first_scan": sg.get("first_scan"), "last_scan": sg.get("last_scan"),
                          "binsearch_span": sg.get("binsearch_span"),
                          "baostock_update_dates": sorted(sg.get("update_dates", []))
                          if isinstance(sg.get("update_dates"), (set, list)) else None,
                          "synthetic": sg.get("synthetic")}
                         for sg in segs],
        }

    if bs is not None:
        meta["bs_queries"] = bs.n_q
        meta["bs_relogins"] = bs.n_relogin
        meta["bs_errors"] = bs.errors[:50]
        bs.logout()
    meta["binsearch_cache_size"] = {k: len(v) for k, v in cache.items()}
    # 把二分定位用到的日期记录下来，便于审计
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n构建元数据 -> {OUT_META}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

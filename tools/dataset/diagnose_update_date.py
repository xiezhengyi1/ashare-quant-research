# -*- coding: utf-8 -*-
"""诊断：baostock 的 `update_date` 到底是什么语义？

背景：全量周扫描后按 `update_date` 分段得到 **978 段**（沪深300 实际只有约 44 次半年度调样
+ 若干次临时调整），且几乎每个段的「二分定位起始日」都比 `first_td(update_date)` 早一个交易日。
高度怀疑 `update_date` 只是**周度数据刷新戳（当周周一）**，而不是指数名单的官方生效日。

本脚本用已保存的扫描结果（无需重扫）做两件事：
  1. 统计 `update_date` 与查询日的关系（是否恒等于「查询日当周周一」）
  2. 找出**成分集合真正发生变化的日期**（周扫描相邻采样不同 -> 二分定位），
     再与 update_date 对照，判断 update_date 能否当生效日证据
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(HERE, "reports")
SCAN_PATH = os.path.join(REPORT_DIR, "bs_index_scan.json")


def week_monday(ds: str) -> str:
    d = dt.date.fromisoformat(ds)
    return (d - dt.timedelta(days=d.weekday())).isoformat()


def main() -> int:
    scanned = json.load(open(SCAN_PATH, encoding="utf-8"))
    cal = scanned["calendar"]
    cal_idx = {d: i for i, d in enumerate(cal)}

    for name in ("csi300", "csi500"):
        recs = [r for r in scanned["indexes"][name]["records"] if r["codes"]]
        print(f"\n================ {name}: 非空采样 {len(recs)} 个 ================")

        # 1) update_date 是否 == 查询日当周周一？
        same_mon = sum(1 for r in recs if r["update_date"] == week_monday(r["date"]))
        print(f"  update_date == 查询日当周周一 : {same_mon}/{len(recs)} "
              f"({100*same_mon/len(recs):.1f}%)")
        # update_date 与查询日的天数差
        dows = Counter(dt.date.fromisoformat(r["update_date"]).strftime("%a") for r in recs)
        print(f"  update_date 的星期分布: {dict(dows)}")
        lag = Counter((dt.date.fromisoformat(r["date"]) -
                       dt.date.fromisoformat(r["update_date"])).days for r in recs)
        print(f"  查询日 - update_date 天数差分布(前8): {dict(sorted(lag.items())[:8])}")

        # 2) 成分集合真正变化的次数
        changes = []
        uniq_sets = []
        for i in range(1, len(recs)):
            if recs[i]["codes"] != recs[i - 1]["codes"]:
                a, b = set(recs[i - 1]["codes"]), set(recs[i]["codes"])
                changes.append({"prev_scan": recs[i - 1]["date"], "scan": recs[i]["date"],
                                "prev_update_date": recs[i - 1]["update_date"],
                                "update_date": recs[i]["update_date"],
                                "n_added": len(b - a), "n_removed": len(a - b)})
        sets_seen = len({tuple(r["codes"]) for r in recs})
        upd_seen = len({r["update_date"] for r in recs})
        print(f"  不同成分集合数: {sets_seen}；不同 update_date 数: {upd_seen}")
        print(f"  **成分集合真正变化的次数: {len(changes)}**（沪深300 预期 ~44 次半年度调样 + 临时调整）")
        print(f"\n  前 12 次成分变化的相邻采样（含各自的 update_date）:")
        print(f"    {'prev_scan':12s} {'scan':12s} {'prev_update_date':>17s} {'update_date':>13s} "
              f"{'+':>4s} {'-':>4s}")
        for c in changes[:12]:
            print(f"    {c['prev_scan']:12s} {c['scan']:12s} {c['prev_update_date']:>17s} "
                  f"{c['update_date']:>13s} {c['n_added']:4d} {c['n_removed']:4d}")
        print(f"\n  ... 最后 6 次:")
        for c in changes[-6:]:
            print(f"    {c['prev_scan']:12s} {c['scan']:12s} {c['prev_update_date']:>17s} "
                  f"{c['update_date']:>13s} {c['n_added']:4d} {c['n_removed']:4d}")

        # 3) 变化是否都发生在 6 月/12 月（官方半年度调样）
        months = Counter(c["scan"][5:7] for c in changes)
        print(f"\n  成分变化发生的月份分布: {dict(sorted(months.items()))}")

        # 4) update_date 是否在变化点前后跟着变
        #    若 update_date 是生效日，那么在成分变化的那一周，其 update_date 应等于变化日所在周的周一
        match = 0
        for c in changes:
            # 变化发生在上一次采样之后、本次采样之前；本次采样的 update_date
            if c["update_date"] == week_monday(c["scan"]):
                match += 1
        print(f"  成分变化的采样中 update_date == 当周周一: {match}/{len(changes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

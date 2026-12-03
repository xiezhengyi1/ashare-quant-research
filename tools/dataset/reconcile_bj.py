# -*- coding: utf-8 -*-
"""对账：为什么我数到 239 例迁移，Lead 报告 248 例？找出差集。"""
from __future__ import annotations

import datetime as dt
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
LAST_DAY = "2026-09-29"

rows = {}
with open(os.path.join(QLIB_DIR, "instruments", "all.txt"), encoding="utf-8") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) == 3:
            rows[p[0]] = (p[1], p[2])

print(f"总 {len(rows)} 条")

# 1) 所有起始日为 2025-10-09 的代码
start_1009 = sorted(c for c, r in rows.items() if r[0] == "2025-10-09")
print(f"\n起始日 == 2025-10-09 的代码: {len(start_1009)} 只")
print("  前缀分布:", dict(sorted(defaultdict(int, {p[:2]: sum(1 for c in start_1009 if c.startswith(p[:2])) for p in [c[:2] for c in start_1009]}).items())))
print("  样本:", start_1009[:8])

# 2) 所有 920xxx 代码及其起始日分布
n920 = {c: r for c, r in rows.items() if c.startswith("BJ920")}
print(f"\nBJ920xxx 代码: {len(n920)} 只")
by_start = defaultdict(int)
for c, r in n920.items():
    by_start[r[0][:7]] += 1
print("  起始年月分布(前12):", dict(sorted(by_start.items())[:12]))

# 3) 旧码(430/83/87)最后日在 2025-09-01..2025-10-08 的
lo, hi = "2025-09-01", "2025-10-08"
oldbj = sorted(c for c, r in rows.items()
               if c.startswith("BJ") and not c.startswith("BJ920") and lo <= r[1] <= hi)
print(f"\n旧码(BJ430/83/87) 最后日在 {lo}..{hi}: {len(oldbj)} 只")
for c in oldbj:
    new = "BJ920" + c[-3:]
    print(f"   {c} last={rows[c][1]}  ->  {new} {rows.get(new)}")

# 4) 枚举所有 920xxx，反查同后3位的旧码
print("\n=== BJ920xxx 反查旧码 ===")
both, only_new, no_old = [], [], []
for c in sorted(n920):
    tail = c[-3:]
    olds = [o for o in rows if o.startswith("BJ") and not o.startswith("BJ920") and o[-3:] == tail]
    if olds:
        for o in olds:
            both.append((o, rows[o][1], c, rows[c][0]))
    else:
        no_old.append(c)
print(f"  能反查到旧码的 920 数: {len({b[2] for b in both})}, 反查不到旧码的: {len(no_old)}")
print(f"  旧码->新码 配对总数: {len(both)}")
c1009 = [b for b in both if b[3] == "2025-10-09"]
print(f"  其中新码起始 == 2025-10-09: {len(c1009)}")
other = [b for b in both if b[3] != "2025-10-09"]
print(f"  新码起始 != 2025-10-09: {len(other)}")
for b in other[:20]:
    print(f"     {b[0]} last={b[1]} -> {b[2]} start={b[3]}")

# 5) 573 口径成员里，有多少是 BJ 且最后日 == 2025-09-30
cut = dt.date(2026, 9, 29) - dt.timedelta(days=120)
d120 = {c for c, r in rows.items() if dt.date.fromisoformat(r[1]) <= cut}
bj_0930_in = sorted(c for c in d120 if c.startswith("BJ") and rows[c][1] == "2025-09-30")
print(f"\n573 口径中 BJ 且最后日==2025-09-30: {len(bj_0930_in)}")
unmatched = [c for c in bj_0930_in if rows.get("BJ920" + c[-3:], ("", ""))[0] != "2025-10-09"]
print(f"  其中未匹配 920+后3位@2025-10-09: {len(unmatched)} -> {unmatched}")

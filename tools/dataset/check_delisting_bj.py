# -*- coding: utf-8 -*-
"""核实「573 只中含 248 只北交所代码迁移」这一说法，并独立复算真退市股的退市前收益。

北交所代码迁移规则（待验证）：旧码 BJ430xxx/83xxxx/87xxxx -> 新码 BJ920 + 旧码后 3 位，
迁移日 2025-09-30（旧码最后交易日）-> 2025-10-09（新码首个交易日）。

输出:
  - 迁移对数命中率（248/248 ?）
  - 真退市股数量与占比
  - 真退市股「退市前 60 个交易日」收益分布（中位数/均值/跌幅超40%比例/最差）
  - 对照组：迁移股的「旧码最后 60 日」收益分布
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
FEAT = os.path.join(QLIB_DIR, "features")

LAST_DAY = "2026-09-29"


def load_all():
    rows = {}
    with open(os.path.join(QLIB_DIR, "instruments", "all.txt"), encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) == 3:
                rows[p[0]] = (p[1], p[2])
    return rows


def close_of(code: str) -> np.ndarray:
    p = os.path.join(FEAT, code.lower(), "close.day.bin")
    if not os.path.exists(p):
        return np.array([])
    return np.fromfile(p, dtype="<f4")


def ret_last60(code: str) -> float:
    """最后 60 个「有 bar」的交易日上的复权收益。"""
    a = close_of(code)[1:]
    v = a[np.isfinite(a) & (a > 0)]
    if v.size < 2:
        return float("nan")
    w = v[-60:] if v.size >= 60 else v
    return float(w[-1] / w[0] - 1.0)


def stats(xs, label):
    xs = [x for x in xs if x == x]
    if not xs:
        print(f"  {label}: 无数据")
        return {}
    a = np.array(xs)
    out = {"n": int(a.size), "median": float(np.median(a)), "mean": float(a.mean()),
           "pct_drop_gt_40": float((a < -0.40).mean()), "min": float(a.min()),
           "pct_positive": float((a > 0).mean())}
    print(f"  {label}: n={out['n']} 中位={out['median']*100:.1f}% 均值={out['mean']*100:.1f}% "
          f"跌幅>40%占比={out['pct_drop_gt_40']*100:.1f}% 最差={out['min']*100:.1f}% "
          f"正收益占比={out['pct_positive']*100:.1f}%")
    return out


def main() -> int:
    allrows = load_all()
    n_total = len(allrows)
    print(f"all.txt 共 {n_total} 条")

    # 最后交易日早于末日的
    stopped = {c: r for c, r in allrows.items() if r[1] < LAST_DAY}
    # 573 口径：最后交易日 <= 末日 - 120 天
    import datetime as dt
    cut = dt.date(2026, 9, 29) - dt.timedelta(days=120)
    d120 = {c: r for c, r in allrows.items() if dt.date.fromisoformat(r[1]) <= cut}
    print(f"最后交易日 <= 末日-120d : {len(d120)} 只（报告 §4.2 的 573 口径）")
    print(f"任意早于末日            : {len(stopped)} 只")

    # ---- 北交所代码迁移识别（注意：有**两波**迁移）
    #   波次 1: 旧码最后交易日 2025-04-30 -> 新码 BJ920xxx 起始 2025-05-06
    #   波次 2: 旧码最后交易日 2025-09-30 -> 新码 BJ920xxx 起始 2025-10-09
    # 判定规则：旧码(BJ 非 920) 的「新码 = BJ920 + 旧码后3位」存在于 all.txt，
    #          且新码起始日晚于旧码最后交易日。
    print("\n=== 北交所代码迁移识别（两波）===")
    migrating = {}
    for c, r in allrows.items():
        if not c.startswith("BJ") or c.startswith("BJ920"):
            continue
        new = "BJ920" + c[-3:]
        nr = allrows.get(new)
        if nr and nr[0] > r[1]:
            migrating[c] = (r[1], new, nr[0])
    waves = defaultdict(int)
    for c, (lastd, new, startd) in migrating.items():
        waves[(lastd, startd)] += 1
    print(f"  旧码 -> 新码 配对总数: {len(migrating)}")
    for (lastd, startd), n in sorted(waves.items()):
        print(f"    旧码最后日 {lastd} -> 新码起始 {startd}: {n} 对")
    newcodes = {v[1] for v in migrating.values()}
    print(f"  涉及新码 {len(newcodes)} 个（存在多旧码指向同一新码的多对一情形）")

    mig_in_573 = {c for c in migrating if c in d120}
    real_delisted = {c for c in d120 if c not in migrating}
    print(f"\n  573 口径中属于代码迁移的: {len(mig_in_573)}")
    print(f"  573 口径中真退市/真停更: {len(real_delisted)}")
    print(f"  真退市占比: {len(real_delisted)}/{n_total} = {100*len(real_delisted)/n_total:.2f}%  "
          f"(按 6157 只股票算 = {100*len(real_delisted)/6157:.2f}%)")

    # ---- 收益分布
    print("\n=== 退市/迁移前 60 个交易日复权收益 ===")
    stats([ret_last60(c) for c in sorted(real_delisted)], "真退市股")
    stats([ret_last60(c) for c in sorted(mig_in_573)], "北交所迁移股(旧码末端)")
    # 对照：仍在市的
    import random
    rng = random.Random(3)
    alive = [c for c, r in allrows.items() if r[1] >= LAST_DAY and not c.startswith("SH000")
             and not c.startswith("SZ399")]
    stats([ret_last60(c) for c in rng.sample(alive, 800)], "在市股(随机800只，同一指标)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

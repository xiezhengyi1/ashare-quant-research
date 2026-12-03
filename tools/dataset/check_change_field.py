# -*- coding: utf-8 -*-
"""量化 change.day.bin 的口径问题：$change 与 $close.pct_change() 是否一致？

背景：抽查发现个别除权日上 $change 给出 -31.3%（原始价 23.82->16.36 的未复权涨跌幅），
而同日真实复权收益只有 -1.4%（与 baostock pctChg 一致）。若用 $change 配合
qlib 默认 limit_threshold=0.095 判定涨跌停，会在除权日产生**虚假涨跌停**。

本脚本在随机样本上统计：
  1) $change 与 $close.pct_change() 的不一致行数/占比
  2) 由该不一致导致的「虚假涨跌停」与「漏判涨跌停」行数
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")
FEAT = os.path.join(QLIB_DIR, "features")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stocks", type=int, default=600)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    codes = sorted(x for x in os.listdir(FEAT) if os.path.isdir(os.path.join(FEAT, x)))
    codes = [c for c in codes if not (c.upper().startswith("sh000") or c.upper().startswith("sz399"))]
    rng = random.Random(args.seed)
    sample = rng.sample(codes, min(args.stocks, len(codes)))

    n_rows = 0
    n_mismatch = 0
    n_false_up = n_false_dn = n_miss_up = n_miss_dn = 0
    worst = []
    diffs_all = []
    mid_examples = []
    for c in sample:
        d = os.path.join(FEAT, c)
        try:
            close = np.fromfile(os.path.join(d, "close.day.bin"), dtype="<f4")[1:]
            chg = np.fromfile(os.path.join(d, "change.day.bin"), dtype="<f4")[1:]
        except OSError:
            continue
        if close.size < 3 or chg.size != close.size:
            continue
        pct = np.full(close.size, np.nan, dtype=np.float64)
        c64 = close.astype(np.float64)
        pct[1:] = np.where(c64[:-1] > 0, c64[1:] / c64[:-1] - 1.0, np.nan)
        m = np.isfinite(pct) & np.isfinite(chg)
        n = int(m.sum())
        n_rows += n
        diff = np.abs(chg[m].astype(np.float64) - pct[m])
        n_mismatch += int((diff > 1e-4).sum())
        if diffs_all is None or len(diffs_all) < 400_000:
            diffs_all.append(diff.astype(np.float32))
        cc, pp = chg[m].astype(np.float64), pct[m]
        n_false_up += int(((cc >= 0.095) & (pp < 0.095)).sum())
        n_false_dn += int(((cc <= -0.095) & (pp > -0.095)).sum())
        n_miss_up += int(((cc < 0.095) & (pp >= 0.095)).sum())
        n_miss_dn += int(((cc > -0.095) & (pp <= -0.095)).sum())
        if diff.size:
            i = int(np.argmax(diff))
            if diff[i] > 0.05:
                worst.append((float(diff[i]), c, float(cc[i]), float(pp[i])))
            # 收集「小但不为零」的差异例子
            if len(mid_examples) < 8:
                sel = np.flatnonzero((diff > 1e-4) & (diff < 1e-2))
                for j in sel[:2]:
                    mid_examples.append((c.upper(), float(cc[j]), float(pp[j]), float(diff[j])))

    alld = np.concatenate(diffs_all) if diffs_all else np.array([0.0])
    print(f"抽样股票 {len(sample)} 只, 有效行 {n_rows:,}")
    print(f"$change 与 $close.pct_change() 相差 > 1e-4 的行: {n_mismatch:,} "
          f"({100.0*n_mismatch/max(1,n_rows):.3f}%)")
    qs = [50, 90, 99, 99.9, 99.99]
    print("\n|$change - $close.pct_change()| 分位数（在抽样的 "
          f"{alld.size:,} 行上）:")
    for q in qs:
        print(f"  p{q}: {np.percentile(alld, q):.3e}")
    print(f"  max: {alld.max():.3e}")
    print(f"  占比 >1e-6: {100.0*(alld>1e-6).mean():.3f}%   "
          f">1e-5: {100.0*(alld>1e-5).mean():.3f}%   "
          f">1e-4: {100.0*(alld>1e-4).mean():.3f}%   "
          f">1e-3: {100.0*(alld>1e-3).mean():.3f}%")
    print("\n「小差异」样例（1e-4 < diff < 1e-2）：")
    for c, a, b, dd in mid_examples:
        print(f"  {c:10s} $change={a:+.6f} pct_change={b:+.6f} diff={dd:.2e}")
    print(f"\n若用 $change 配合 limit_threshold=0.095：")
    print(f"  虚假涨停（$change>=+9.5% 但真实复权收益 <+9.5%）: {n_false_up:,}")
    print(f"  虚假跌停（$change<=-9.5% 但真实复权收益 >-9.5%）: {n_false_dn:,}")
    print(f"  漏判涨停（真实 >=+9.5% 但 $change <+9.5%）        : {n_miss_up:,}")
    print(f"  漏判跌停（真实 <=-9.5% 但 $change >-9.5%）        : {n_miss_dn:,}")
    worst.sort(reverse=True)
    print(f"\n最大偏差 TOP10（|$change - 真实复权收益| > 5% 的共 {len(worst)} 例）:")
    for w, c, a, b in worst[:10]:
        print(f"  {c.upper():10s} |diff|={w:7.4f}  $change={a:+8.4f}  真实={b:+8.4f}")
    print("\n结论：`$change` 在除权除息日会给出**未复权**的涨跌幅，不能用于涨跌停判定或收益计算；"
          "\n      应改用 `$close.pct_change()`（与 baostock pctChg 一致）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

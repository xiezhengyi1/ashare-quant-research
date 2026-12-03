# -*- coding: utf-8 -*-
"""一键重建 data/qlib/cn_data_v2 数据集（含全部校验）。

用法:
  python run_all.py                 # 跑全部步骤
  python run_all.py --steps 1,2      # 只跑指定步骤
  python run_all.py --list           # 列出步骤
  python run_all.py --from 4         # 从第 4 步开始

步骤:
  1 download         下载 chenditc/investment_data release 的 qlib_bin.tar.gz（校验 sha256）
  2 extract          解包到 data/qlib/cn_data_v2（纯 Python tarfile，防路径穿越）
  3 fix_instruments  修复 csi300.txt 中的坏代码 SHT00018 -> SH600018（幂等，自动备份）
  4 universe         生成 instruments/univ_liquid300.txt（时点内流动性池）
  5 validate_index   用 baostock + unliftedq 交叉验证 csi300/csi500 的 PIT 成分
  6 verify           全量自检 verify_data.py（结构 + qlib 加载 + baostock 交叉验证）
  7 check_universe   验收 univ_liquid300（逐交易日恰好 300 只）
  8 summarize        汇总所有报告数字

注意：所有子进程都以 tools/dataset 为 cwd 启动 —— 工作区根目录下有一个名为 `qlib` 的
仓库目录，若以工作区根为 cwd，`import qlib` 会命中该目录形成命名空间包遮蔽。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

STEPS = [
    ("download", "下载 investment_data release (qlib_bin.tar.gz + sha256 校验)",
     ["download_qlib_bin.py", "2026-09-29"]),
    ("extract", "解包到 data/qlib/cn_data_v2",
     ["extract_qlib_bin.py"]),
    ("fix_instruments", "修复 csi300.txt 坏代码 SHT00018 -> SH600018",
     ["fix_instruments.py"]),
    ("universe", "生成 instruments/univ_liquid300.txt（时点内流动性池）",
     ["make_universe.py"]),
    ("validate_index", "交叉验证 csi300/csi500 PIT 成分",
     ["validate_index_pit.py"]),
    ("verify", "全量自检 verify_data.py",
     ["verify_data.py", "--stocks", "40"]),
    ("check_universe", "验收 univ_liquid300",
     ["check_universe.py"]),
    ("summarize", "汇总报告",
     ["summarize_reports.py"]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default=None, help="逗号分隔的步骤号或名称，如 1,2 或 download,extract")
    ap.add_argument("--from", dest="from_step", type=int, default=None, help="从第 N 步开始")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="某步失败仍继续")
    args = ap.parse_args()

    if args.list:
        for i, (name, desc, _) in enumerate(STEPS, 1):
            print(f"  {i}  {name:18s} {desc}")
        return 0

    selected = list(range(len(STEPS)))
    if args.from_step:
        selected = [i for i in selected if i + 1 >= args.from_step]
    if args.steps:
        want = {x.strip() for x in args.steps.split(",") if x.strip()}
        sel = []
        for i, (name, _, _) in enumerate(STEPS):
            if str(i + 1) in want or name in want:
                sel.append(i)
        selected = sel
    if not selected:
        print("没有选中任何步骤")
        return 1

    print(f"数据集根: {ROOT}")
    print(f"将执行 {len(selected)} 步: {[STEPS[i][0] for i in selected]}\n")
    results = []
    for i in selected:
        name, desc, argv = STEPS[i]
        print(f"\n{'='*70}\n[{i+1}/{len(STEPS)}] {name} — {desc}\n{'='*70}", flush=True)
        t0 = time.time()
        cmd = [sys.executable, os.path.join(HERE, argv[0])] + argv[1:]
        p = subprocess.run(cmd, cwd=HERE)
        dt = time.time() - t0
        results.append((name, p.returncode, dt))
        print(f"--- [{name}] exit={p.returncode} {dt:.1f}s ---", flush=True)
        if p.returncode != 0 and not args.keep_going:
            print(f"\n步骤 {name} 失败（exit={p.returncode}），中止。用 --keep-going 可继续。")
            break

    print(f"\n{'='*70}\n汇总\n{'='*70}")
    ok = True
    for name, rc, dt in results:
        print(f"  {'OK ' if rc == 0 else 'FAIL'} {name:18s} exit={rc} {dt:7.1f}s")
        ok = ok and rc == 0
    print("\n全部通过" if ok else "\n存在失败步骤")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

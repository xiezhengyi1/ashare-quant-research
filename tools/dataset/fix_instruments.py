# -*- coding: utf-8 -*-
"""修复自带 instruments/csi300.txt 中的坏代码 SHT00018 -> SH600018。

证据链（全部可复现）:
  1) SHT00018 不符合 `^(SH|SZ|BJ)\\d{6}$`，且是 csi300.txt 中**唯一**不在 features/ 里的代码；
  2) SHT00018 的 7 个区间为 2005-04-08 → 2007-01-03，SH600018 的首个区间恰为 2007-01-04，
     两段严格首尾相接、无重叠无空洞 -> 同一只股票（上港集团 600018）；
  3) baostock 的 query_hs300_stocks 在 2006-03-08 / 2006-08-11 / 2006-10-27 / 2006-12-12
     这四个日期都返回 SH600018 为成分，而 SHT00018 在任何日期都不是成分；
  4) 修复后 csi300 的独特代码数 949 -> 948，与 baostock 的 Jaccard 在这些日期应升至 1.0。

安全性:
  * 只做逐字节的代码替换（SHT00018 -> SH600018），不改动任何日期；
  * 原文备份到 tools/dataset/patches/csi300.txt.orig（幂等：已备份则不覆盖）；
  * 可随时用 --revert 从备份还原。

用法: python fix_instruments.py [--revert]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
INST = os.path.join(ROOT, "data", "qlib", "cn_data_v2", "instruments")
PATCH_DIR = os.path.join(HERE, "patches")

BAD, GOOD = "SHT00018", "SH600018"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    target = os.path.join(INST, "csi300.txt")
    backup = os.path.join(PATCH_DIR, "csi300.txt.orig")
    os.makedirs(PATCH_DIR, exist_ok=True)

    if args.revert:
        if not os.path.exists(backup):
            print("没有备份，无法还原")
            return 1
        shutil.copy2(backup, target)
        print(f"已从备份还原 {target}")
        return 0

    if not os.path.exists(target):
        print("找不到", target)
        return 1

    with open(target, "r", encoding="utf-8") as f:
        lines = f.readlines()

    n_bad = sum(1 for ln in lines if ln.startswith(BAD + "\t"))
    n_good = sum(1 for ln in lines if ln.startswith(GOOD + "\t"))
    print(f"修复前: {BAD} 行 {n_bad}, {GOOD} 行 {n_good}, 总行数 {len(lines)}")

    if n_bad == 0:
        print("没有需要修复的坏代码（可能已修复过），退出。")
        return 0

    if not os.path.exists(backup):
        shutil.copy2(target, backup)
        print(f"原文已备份 -> {backup}")
    else:
        print(f"备份已存在，保留不覆盖 -> {backup}")

    out = [ln.replace(BAD, GOOD, 1) if ln.startswith(BAD + "\t") else ln for ln in lines]
    assert len(out) == len(lines)
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(out)
    os.replace(tmp, target)

    with open(target, "r", encoding="utf-8") as f:
        lines2 = f.readlines()
    print(f"修复后: {BAD} 行 {sum(1 for ln in lines2 if ln.startswith(BAD + chr(9)))}"
          f", {GOOD} 行 {sum(1 for ln in lines2 if ln.startswith(GOOD + chr(9)))}, 总行数 {len(lines2)}")
    assert len(lines2) == len(lines), "行数变化！"
    with open(os.path.join(PATCH_DIR, "PATCH_LOG.md"), "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%dT%H:%M:%S')} csi300.txt: "
                f"{BAD} -> {GOOD} ({n_bad} 行), 总行数 {len(lines)} 不变, 备份 csi300.txt.orig\n")
    print("完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

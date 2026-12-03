# -*- coding: utf-8 -*-
"""安全解包 qlib_bin.tar.gz 到 data/qlib/cn_data_v2/。

* 纯 Python tarfile 逐成员解包，避免中文路径 + 外部 tar 的编码问题
* 拒绝绝对路径 / `..` / 符号链接（防 tar 路径穿越）
* 先打印顶层结构，解包后统计 features/calendars/instruments
"""
from __future__ import annotations

import argparse
import os
import sys
import tarfile
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")


def safe_members(tf: tarfile.TarFile, dest: str, strip: int = 0) -> list[tuple[tarfile.TarInfo, str]]:
    """返回 [(member, 相对路径)]，已剥离前 strip 层目录并做路径穿越防护。"""
    dest_abs = os.path.abspath(dest)
    out = []
    for m in tf.getmembers():
        if m.issym() or m.islnk():
            print(f"  [skip] link member: {m.name}")
            continue
        if not (m.isfile() or m.isdir()):
            continue
        parts = [p for p in m.name.replace("\\", "/").split("/") if p not in ("", ".")]
        parts = parts[strip:]
        if not parts:
            continue
        rel = "/".join(parts)
        target = os.path.abspath(os.path.join(dest_abs, *parts))
        if not target.startswith(dest_abs + os.sep) and target != dest_abs:
            print(f"  [skip] path traversal: {m.name}")
            continue
        out.append((m, rel))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default=os.path.join(
        r"C:\Temp\dl", "investment_data_2026-09-29", "qlib_bin.tar.gz"))
    ap.add_argument("--dest", default=QLIB_DIR)
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--strip", type=int, default=1, help="剥离的顶层目录层数（本 tar 为 1: qlib_bin/）")
    args = ap.parse_args()

    if not os.path.exists(args.tar):
        print("tar not found:", args.tar)
        return 1

    print(f"tar  : {args.tar} ({os.path.getsize(args.tar):,} bytes)")
    print(f"dest : {args.dest}   strip={args.strip}")

    with tarfile.open(args.tar, "r:gz") as tf:
        members = safe_members(tf, args.dest, args.strip)
        print(f"\n成员总数: {len(members)}")
        top = Counter(rel.split("/")[0] for _, rel in members)
        print("顶层结构:", dict(top))
        second = Counter("/".join(rel.split("/")[:2]) for _, rel in members
                         if len(rel.split("/")) >= 2)
        print("二级样本:", dict(list(sorted(second.items()))[:12]))
        if args.list_only:
            for m, rel in members[:20]:
                print("   ", rel, m.size)
            return 0

        os.makedirs(args.dest, exist_ok=True)
        t0 = time.time()
        n = 0
        for m, rel in members:
            parts = rel.split("/")
            target = os.path.join(args.dest, *parts)
            if m.isdir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            with open(target, "wb") as f:
                while True:
                    b = src.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            n += 1
            if n % 5000 == 0:
                print(f"  ... {n}/{len(members)} 文件已解包 ({time.time()-t0:.0f}s)", flush=True)
        print(f"\n解包完成: {n} 个文件, {time.time()-t0:.0f}s")

    print("\n=== 结果统计 ===")
    for sub in ["calendars", "features", "instruments"]:
        p = os.path.join(args.dest, sub)
        if not os.path.isdir(p):
            print(f"  {sub}: MISSING")
            continue
        if sub == "features":
            dirs = [x for x in os.listdir(p) if os.path.isdir(os.path.join(p, x))]
            tot = sum(len(os.listdir(os.path.join(p, x))) for x in dirs[:5])
            print(f"  {sub}: {len(dirs)} 个股票目录 (前5个共 {tot} 个字段文件)")
            if dirs:
                print(f"    样本目录 {dirs[:5]} -> {sorted(os.listdir(os.path.join(p, dirs[0])))}")
        else:
            files = sorted(os.listdir(p))
            print(f"  {sub}: {files}")

    cal = os.path.join(args.dest, "calendars", "day.txt")
    if os.path.exists(cal):
        with open(cal, "r", encoding="utf-8") as f:
            lines = [x.strip() for x in f if x.strip()]
        print(f"\n  calendars/day.txt: {len(lines)} 行, 首={lines[0]} 末={lines[-1]}")
    inst = os.path.join(args.dest, "instruments")
    if os.path.isdir(inst):
        for fn in sorted(os.listdir(inst)):
            p = os.path.join(inst, fn)
            with open(p, "r", encoding="utf-8") as f:
                ls = [x for x in f if x.strip()]
            print(f"  instruments/{fn}: {len(ls)} 行  首={ls[0].strip() if ls else '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

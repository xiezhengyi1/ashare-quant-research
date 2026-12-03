# -*- coding: utf-8 -*-
"""打印交付文件的 sha256 / 行数 / 规模（给 auditor 的交付清单）。"""
import hashlib
import os

INST = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "data", "qlib", "cn_data_v2", "instruments")

for f in ["univ_liquid300.txt", "csi300.txt", "csi500.txt", "all.txt"]:
    p = os.path.join(INST, f)
    if not os.path.exists(p):
        print(f"{f}: (不存在)")
        continue
    data = open(p, "rb").read()
    n = data.count(b"\n")
    codes = set()
    for line in data.decode("utf-8").splitlines():
        q = line.split("\t")
        if q:
            codes.add(q[0])
    print(f"{f}: sha256={hashlib.sha256(data).hexdigest()} bytes={len(data)} lines={n} codes={len(codes)}")

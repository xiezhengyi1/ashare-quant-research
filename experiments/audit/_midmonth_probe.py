"""Tiny mid-month probe: does the dataset apply CSI300 reviews at month-end (stale)?"""
import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
D = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\data\qlib\cn_data_v2")
A = pd.DataFrame(
    [(p[0], pd.Timestamp(p[1]), pd.Timestamp(p[2]))
     for p in (l.strip().split("\t") for l in open(D / "instruments" / "csi300.txt", encoding="utf-8"))
     if len(p) >= 3], columns=["code", "start", "end"])


def ours(d):
    t = pd.Timestamp(d)
    return set(A.loc[(A.start <= t) & (A.end >= t), "code"])


def b2q(c):
    a, b = c.split(".")
    return a.upper() + b


import baostock as bs
bs.login()
print("mid-month probes (expose the stale window if the dataset applies reviews at month-end):")
print("  date          Jaccard   only_ds / only_bs   bs_update_date")
for d in ["2018-12-20", "2021-06-16", "2021-06-25", "2024-06-20", "2024-06-26", "2015-06-17"]:
    rs = bs.query_hs300_stocks(date=d)
    ext, upd = set(), []
    while rs.error_code == "0" and rs.next():
        r = rs.get_row_data()
        ext.add(b2q(r[1]) if "." in r[1] else r[1].upper())
        upd.append(r[0])
    o = ours(d)
    j = len(o & ext) / max(1, len(o | ext))
    print(f"  {d:12s} {j:8.4f}   {len(o-ext):>3d} / {len(ext-o):>3d}       {sorted(set(upd))[:2]}")
bs.logout()

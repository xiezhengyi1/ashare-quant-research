"""When does baostock adopt the set the dataset introduced on 2021-06-30?"""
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
    return c.split(".")[0].upper() + c.split(".")[1]


import baostock as bs
bs.login()
target = ours("2021-06-30")          # the set the dataset introduced on 2021-06-30
print("dataset set introduced 2021-06-30; looking for when baostock adopts it")
print(f"  {'date':12s} {'bs_update_date':>15s} {'Jaccard(ds0630)':>17s} {'Jaccard(ds_today)':>18s}")
for d in ["2021-07-05", "2021-08-02", "2021-08-31", "2021-09-06", "2021-09-10",
          "2021-09-13", "2021-09-14", "2021-09-30", "2021-10-08", "2021-12-31"]:
    rs = bs.query_hs300_stocks(date=d)
    ext, upd = set(), []
    while rs.error_code == "0" and rs.next():
        r = rs.get_row_data()
        ext.add(b2q(r[1]) if "." in r[1] else r[1].upper())
        upd.append(r[0])
    o = ours(d)
    j_t = len(target & ext) / max(1, len(target | ext))
    j_o = len(o & ext) / max(1, len(o | ext))
    print(f"  {d:12s} {str(sorted(set(upd))[:1]):>15s} {j_t:17.4f} {j_o:18.4f}")
bs.logout()
print()
print("  If Jaccard(ds0630) jumps to 1.0 only around mid-September, the dataset applied")
print("  a ~2.5-month-early change on 2021-06-30 -> ~55 trading days of LOOK-AHEAD on 8.3% of names.")
print("  If it stays < 1.0, the dataset's 06-30 set is simply wrong/unrecoverable.")

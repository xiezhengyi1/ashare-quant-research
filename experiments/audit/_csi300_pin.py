"""Pin the exact 2021-06 CSI300 mechanism: dataset vs baostock day by day."""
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
dates = ["2021-06-09", "2021-06-10", "2021-06-11", "2021-06-15", "2021-06-16",
         "2021-06-25", "2021-06-29", "2021-06-30", "2021-07-01", "2021-07-05"]
print("  date          ds_n  bs_n  Jaccard  only_ds  only_bs   bs_list_id(update_date)")
cache = {}
for d in dates:
    rs = bs.query_hs300_stocks(date=d)
    ext, upd = set(), []
    while rs.error_code == "0" and rs.next():
        r = rs.get_row_data()
        ext.add(b2q(r[1]) if "." in r[1] else r[1].upper())
        upd.append(r[0])
    o = ours(d)
    j = len(o & ext) / max(1, len(o | ext))
    print(f"  {d:12s} {len(o):>5d} {len(ext):>5d}  {j:7.4f}  {len(o-ext):>6d}  {len(ext-o):>6d}   {sorted(set(upd))[:1]}")
    cache[d] = ext

print()
print("  Is the dataset's 2021-06-30 set equal to baostock's PRE-review list (2021-06-11)?")
pre = cache["2021-06-11"]
mid = cache["2021-06-16"]
d30 = ours("2021-06-30")
d29 = ours("2021-06-29")
print(f"    dataset(06-30) == baostock(06-11 pre-review) ? {d30 == pre}   diff={len(d30 ^ pre)}")
print(f"    dataset(06-30) == baostock(06-16 post-review)? {d30 == mid}   diff={len(d30 ^ mid)}")
print(f"    dataset(06-29) == baostock(06-16 post-review)? {d29 == mid}   diff={len(d29 ^ mid)}")
print(f"    dataset(06-29) == dataset(06-30)             ? {d29 == d30}")
print()
print("  So: the dataset holds the POST-review list through 06-29 and then, on 06-30,")
print("  switches to the PRE-review list -> it is 12 trading days LATE in reverting,")
print("  i.e. the 06-14 review is applied on time and then UNDONE on 06-30.")
bs.logout()

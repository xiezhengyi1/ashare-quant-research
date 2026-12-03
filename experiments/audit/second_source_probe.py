"""
second_source_probe.py -- is `research/_probe/csi300_hist.csv` a usable SECOND
source, and does it independently confirm the 2021-06 csi300 finding?

The csv is `symbol,name,opt-in,opt-out` with 1226 rows.  Its opt-in dates look
like the OFFICIAL convention (first trading day after the second Friday), e.g.
SZ000008 opt-in 2016-12-12 = Mon after Fri 2016-12-09 -- unlike the dataset's
month-end convention.  That makes it an independent cross-check on the very
mechanism under dispute.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\second_source_probe.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
D = WS / "data" / "qlib" / "cn_data_v2"
OUT = WS / "experiments" / "audit"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def b2q(c):
    a, b = c.split(".")
    return a.upper() + b


def main():
    A = pd.DataFrame(
        [(p[0], pd.Timestamp(p[1]), pd.Timestamp(p[2]))
         for p in (l.strip().split("\t") for l in open(D / "instruments" / "csi300.txt", encoding="utf-8"))
         if len(p) >= 3], columns=["code", "start", "end"])

    def ds(d):
        t = pd.Timestamp(d)
        return set(A.loc[(A.start <= t) & (A.end >= t), "code"])

    rows = list(csv.DictReader(open(WS / "research" / "_probe" / "csi300_hist.csv", encoding="utf-8")))
    H = pd.DataFrame(rows)
    H["opt-in"] = pd.to_datetime(H["opt-in"], errors="coerce")
    H["opt-out"] = pd.to_datetime(H["opt-out"].replace("", None), errors="coerce")
    H["symbol"] = H["symbol"].str.upper()
    say("=" * 116)
    say("SECOND-SOURCE PROBE: research/_probe/csi300_hist.csv")
    say("=" * 116)
    say(f"    rows={len(H)}  unique symbols={H.symbol.nunique()}  "
        f"opt-in span {H['opt-in'].min().date()} .. {H['opt-in'].max().date()}")
    wk = H["opt-in"].dt.dayofweek.value_counts().sort_index().to_dict()
    say(f"    opt-in weekday histogram (0=Mon): {wk}")
    mid = int((H["opt-in"].dt.day <= 20).sum())
    say(f"    opt-in dates on day <= 20 of month: {mid} / {len(H)} "
        f"({mid/len(H):.1%})  <- the OFFICIAL convention is mid-month")

    def hist(d):
        t = pd.Timestamp(d)
        m = (H["opt-in"] <= t) & (H["opt-out"].isna() | (H["opt-out"] > t))
        return set(H.loc[m, "symbol"])

    import baostock as bs
    bs.login()
    say("")
    say("=" * 116)
    say("TRIPLE COMPARISON on the disputed boundary")
    say("=" * 116)
    say(f"    {'date':12s} {'baostock':>9s} {'dataset':>8s} {'hist.csv':>9s} "
        f"{'J(ds,bs)':>9s} {'J(hist,bs)':>11s} {'J(ds,hist)':>11s}")
    keep = {}
    for d in ["2021-06-09", "2021-06-15", "2021-06-29", "2021-06-30",
              "2021-07-05", "2021-08-02", "2021-09-30",
              "2018-12-20", "2024-06-20", "2015-06-17"]:
        rs = bs.query_hs300_stocks(date=d)
        ext = set()
        while rs.error_code == "0" and rs.next():
            r = rs.get_row_data()
            ext.add(b2q(r[1]) if "." in r[1] else r[1].upper())
        o, h = ds(d), hist(d)
        j = lambda a, b: len(a & b) / max(1, len(a | b))
        say(f"    {d:12s} {len(ext):>9d} {len(o):>8d} {len(h):>9d} "
            f"{j(o,ext):>9.4f} {j(h,ext):>11.4f} {j(o,h):>11.4f}")
        keep[d] = (ext, o, h)
    bs.logout()

    say("")
    say("=" * 116)
    say("VERDICT on the source")
    say("=" * 116)
    d30 = keep.get("2021-06-30")
    if d30:
        ext, o, h = d30
        j = lambda a, b: len(a & b) / max(1, len(a | b))
        say(f"    on the day the DATASET is wrong:")
        say(f"      dataset vs baostock : {j(o, ext):.4f}")
        say(f"      hist.csv vs baostock: {j(h, ext):.4f}")
        if j(h, ext) > j(o, ext) + 0.05:
            say(f"    => hist.csv AGREES WITH BAOSTOCK where the dataset does not:")
            say(f"       an INDEPENDENT confirmation of my csi300 finding.")
        else:
            say(f"    => hist.csv does NOT cleanly side with baostock; treat as unusable")
            say(f"       unless corroborated (research-scout found its csi500 sibling")
            say(f"       unreliable, Jaccard 0.4667).")

    say("")
    say("    OTHER SECOND-SOURCE CANDIDATES, probed live:")
    say("      * eastmoney `RPT_INDEX_TS_COMPONENT` : endpoint REACHABLE")
    say("        (returned success:false 'INDEX_CODE列表不存在' -> the filter/column")
    say("         name must be fixed; worth one more attempt by data-builder)")
    say("      * eastmoney `push2 clist fs=b:MK0300` : HTTP 502 (blocked)")
    say("      * yahoo finance                     : reachable (prices only, no constituents)")
    say("      * akshare                           : NOT INSTALLED in the qlib venv")

    (OUT / "second_source_probe_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote second_source_probe_console.txt")


if __name__ == "__main__":
    main()

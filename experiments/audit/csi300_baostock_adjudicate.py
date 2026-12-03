"""
csi300_baostock_adjudicate.py -- find the EXACT date on which baostock switches
CSI300 membership around the June 2021 review, and compare with the dataset's
transition (which the PIT audit located on 2021-06-30).

Outcome decides between:
  (a) dataset ~1 bar early   -> minor, documentable
  (b) dataset ~60 bars early -> real look-ahead, must go in the report

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\csi300_baostock_adjudicate.py
"""
from __future__ import annotations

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


def b2q(code: str) -> str:
    a, b = code.split(".")
    return a.upper() + b


def main():
    A = pd.DataFrame(
        [(p[0], pd.Timestamp(p[1]), pd.Timestamp(p[2]))
         for p in (l.strip().split("\t") for l in open(D / "instruments" / "csi300.txt", encoding="utf-8"))
         if len(p) >= 3],
        columns=["code", "start", "end"])

    def ours(d):
        t = pd.Timestamp(d)
        return set(A.loc[(A.start <= t) & (A.end >= t), "code"])

    import baostock as bs
    lg = bs.login()
    say(f"baostock login: {lg.error_code} {lg.error_msg}")

    # ---- 0. debug the row format ----------------------------------------
    rs = bs.query_hs300_stocks(date="2021-06-30")
    first = None
    n = 0
    ext630 = set()
    while rs.error_code == "0" and rs.next():
        row = rs.get_row_data()
        if first is None:
            first = row
        n += 1
        code = row[0]
        if "." in code:
            ext630.add(b2q(code))
        else:
            ext630.add(code.upper())
    say(f"    raw row format sample: {first}   n={n}")
    say(f"    baostock 2021-06-30 members: {len(ext630)}")

    o630 = ours("2021-06-30")
    say(f"    dataset  2021-06-30 members: {len(o630)}")
    say(f"    Jaccard = {len(o630 & ext630) / max(1, len(o630 | ext630)):.4f}   "
        f"symmetric diff = {len(o630 ^ ext630)}")

    # ---- 1. scan the transition window ----------------------------------
    say("")
    say("=" * 112)
    say("TRANSITION SCAN 2021-06-15 .. 2021-07-16  (trading days only)")
    say("=" * 112)
    C = pd.to_datetime([x.strip() for x in open(D / "calendars" / "day.txt") if x.strip()])
    win = C[(C >= pd.Timestamp("2021-06-15")) & (C <= pd.Timestamp("2021-07-16"))]
    say(f"    {'date':12s} {'baostock':>9s} {'dataset':>8s} {'common':>7s} {'Jac':>7s} "
        f"{'bs change vs prev':>18s}")
    prev = None
    bs_transition = ds_transition = None
    for d in win:
        s = d.strftime("%Y-%m-%d")
        rs = bs.query_hs300_stocks(date=s)
        ext = set()
        while rs.error_code == "0" and rs.next():
            c = rs.get_row_data()[0]
            ext.add(b2q(c) if "." in c else c.upper())
        o = ours(d)
        chg = "" if prev is None else f"{len(ext - prev)}in/{len(prev - ext)}out"
        if prev is not None and ext != prev and bs_transition is None:
            bs_transition = s
        prev = ext
        say(f"    {s:12s} {len(ext):>9d} {len(o):>8d} {len(ext & o):>7d} "
            f"{len(ext & o)/max(1,len(ext|o)):>7.4f} {chg:>18s}")

    ds_trans = [str(d.date()) for d in C
                if pd.Timestamp("2021-06-01") <= d <= pd.Timestamp("2021-07-31")
                and ours(d) != ours(d - pd.Timedelta(days=1)) or False]
    # membership differs between consecutive trading days
    ds_trans = []
    winj = C[(C >= pd.Timestamp("2021-06-01")) & (C <= pd.Timestamp("2021-07-31"))]
    for i in range(1, len(winj)):
        if ours(winj[i]) != ours(winj[i - 1]):
            ds_trans.append(str(winj[i].date()))

    say("")
    say(f"    baostock transition date : {bs_transition}")
    say(f"    dataset  transition date(s): {ds_trans}")
    if bs_transition and ds_trans:
        lag = int(C.searchsorted(pd.Timestamp(bs_transition)) - C.searchsorted(pd.Timestamp(ds_trans[0])))
        say(f"    -> dataset leads baostock by {lag} trading day(s)")
        if abs(lag) <= 2:
            say("    ==> VERDICT (a): the dataset is at most ~1-2 bars early. MINOR.")
        elif lag > 20:
            say("    ==> VERDICT (b): the dataset is MANY bars early -> REAL LOOK-AHEAD.")
        else:
            say(f"    ==> VERDICT: intermediate lag of {lag} bars.")
    else:
        say("    ==> could not pin both transitions; see the table above.")

    # ---- 2. how many reviews does the dataset have per year? ------------
    say("")
    say("=" * 112)
    say("REVIEW CADENCE: how many membership changes per year?  (CSI300 is SEMI-ANNUAL)")
    say("=" * 112)
    allc = C[(C >= pd.Timestamp("2015-01-01")) & (C <= pd.Timestamp("2026-09-29"))]
    changes = []
    for i in range(1, len(allc)):
        a, b = ours(allc[i - 1]), ours(allc[i])
        if a != b:
            changes.append((str(allc[i].date()), len(b - a), len(a - b)))
    by_year = {}
    for d, i_, o_ in changes:
        by_year.setdefault(d[:4], []).append(d)
    say(f"    total membership changes 2015-2026: {len(changes)}")
    for y in sorted(by_year):
        say(f"      {y}: {len(by_year[y])} change(s)  {by_year[y]}")
    say("    -> CSI300 reviews semi-annually (June & December).  A year with 0 or >4")
    say("       changes would be a red flag.")

    (OUT / "csi300_baostock_adjudicate_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote csi300_baostock_adjudicate_console.txt")


if __name__ == "__main__":
    main()

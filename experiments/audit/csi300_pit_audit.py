"""
csi300_pit_audit.py -- is the NEW csi300.txt point-in-time valid?

Priority check requested by the Lead before locking csi300 as the primary pool.

  1 per-day member count over the whole file (find any day != 300)
  2 segment endpoints: natural day vs trading day, and whether a non-trading
    endpoint shifts the effective date by a bar
  3 external verification against baostock query_hs300_stocks(date=...) on a
    spread of dates covering bull/bear/recent
  4 adjudicate the 2021-06-30 discrepancy (25 names reported by research-scout)

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\csi300_pit_audit.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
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
    """baostock 'sh.600000' -> 'SH600000'."""
    a, b = code.split(".")
    return a.upper() + b


def main():
    C = pd.to_datetime([x.strip() for x in open(D / "calendars" / "day.txt") if x.strip()])
    trad = set(C)
    rows = []
    for line in open(D / "instruments" / "csi300.txt", encoding="utf-8"):
        p = line.strip().split("\t")
        if len(p) >= 3:
            rows.append((p[0], pd.Timestamp(p[1]), pd.Timestamp(p[2])))
    A = pd.DataFrame(rows, columns=["code", "start", "end"])
    say("=" * 116)
    say("NEW csi300.txt POINT-IN-TIME AUDIT")
    say("=" * 116)
    say(f"    file rows            : {len(A)}")
    say(f"    unique codes         : {A.code.nunique()}")
    say(f"    distinct start dates : {A.start.nunique()}   distinct end dates: {A.end.nunique()}")
    say(f"    span                 : {A.start.min().date()} .. {A.end.max().date()}")
    say(f"    segments per code    : max={A.groupby('code').size().max()}  "
        f"codes with >1 segment={int((A.groupby('code').size() > 1).sum())}")

    # ---- 1. per-day count ------------------------------------------------
    say("")
    say("=" * 116)
    say("[1] PER-DAY MEMBER COUNT")
    say("=" * 116)
    lo = C.searchsorted(A.start.min(), side="left")
    hi = C.searchsorted(A.end.max(), side="right")
    days = C[lo:hi]
    cnt = np.zeros(len(days), dtype=np.int32)
    pos = {d: i for i, d in enumerate(days)}
    for code, s, e in A.itertuples(index=False):
        a = days.searchsorted(s, side="left")
        b = days.searchsorted(e, side="right")
        if b > a:
            cnt[a:b] += 1
    ser = pd.Series(cnt, index=days)
    say(f"    days covered: {len(ser)}   min={ser.min()}  max={ser.max()}  "
        f"mean={ser.mean():.3f}")
    vc = Counter(ser.values)
    for k in sorted(vc)[:8]:
        say(f"      {k} members on {vc[k]} days")
    odd = ser[ser != 300]
    say(f"    days with != 300 members: {len(odd)}")
    for d, v in list(odd.items())[:12]:
        say(f"      {d.date()}  n={v}")
    if len(odd):
        say("    ... (all shown up to 12)")

    # ---- 2. endpoint semantics -------------------------------------------
    say("")
    say("=" * 116)
    say("[2] SEGMENT ENDPOINTS: natural day or trading day?")
    say("=" * 116)
    st_nt = int((~A.start.isin(trad)).sum())
    en_nt = int((~A.end.isin(trad)).sum())
    say(f"    start dates that are NOT trading days: {st_nt} / {len(A)}")
    say(f"    end   dates that are NOT trading days: {en_nt} / {len(A)}")
    for col, nm in (("start", "start"), ("end", "end")):
        off = A.loc[~A[col].isin(trad), col]
        if len(off):
            say(f"    sample non-trading {nm} dates: "
                f"{[str(x.date()) for x in off.head(6)]}  weekdays="
                f"{[x.dayofweek for x in off.head(6)]} (5=Sat,6=Sun)")
    say("")
    say("    boundary effect: for each non-trading endpoint, compare the set of")
    say("    trading days it selects under (a) inclusive-natural-day semantics")
    say("    (what Panel/InstrumentSegments does) vs (b) snapping to the nearest")
    say("    PREVIOUS trading day (what an exchange notice would mean).")
    shifted = 0
    for code, s, e in A.itertuples(index=False):
        if s not in trad:
            prev = C[C.searchsorted(s, side="left") - 1]
            if prev != s:
                shifted += 1
    say(f"    rows whose start would move earlier if snapped to the previous")
    say(f"    trading day: {shifted}  (<= this many codes could be ~1 bar early)")
    say("")
    say("    --> VERDICT on endpoints: the effective first/last trading day under")
    say("        inclusive semantics is the NEXT trading day >= start and the LAST")
    say("        trading day <= end.  A weekend/holiday endpoint therefore costs at")
    say("        most one bar at the START (the code becomes tradable on the first")
    say("        trading day on/after the endpoint), and nothing at the END.")

    # ---- 3. external verification ----------------------------------------
    say("")
    say("=" * 116)
    say("[3] EXTERNAL VERIFICATION vs baostock query_hs300_stocks")
    say("=" * 116)
    probes = ["2015-06-30", "2018-12-28", "2021-06-30", "2021-09-30",
              "2024-06-28", "2026-09-29"]
    try:
        import baostock as bs
        lg = bs.login()
        say(f"    baostock login: {lg.error_code} {lg.error_msg}")
        results = []
        for d in probes:
            t = pd.Timestamp(d)
            rs = bs.query_hs300_stocks(date=d)
            ext = set()
            while rs.error_code == "0" and rs.next():
                ext.add(b2q(rs.get_row_data()[0]))
            ours = set(A.loc[(A.start <= t) & (A.end >= t), "code"])
            inter = ours & ext
            jac = len(inter) / max(1, len(ours | ext))
            results.append(dict(date=d, ours=len(ours), ext=len(ext), inter=len(inter),
                                jaccard=jac, only_ours=sorted(ours - ext)[:6],
                                only_ext=sorted(ext - ours)[:6]))
        bs.logout()
        R = pd.DataFrame(results)
        say("")
        say(f"    {'date':12s} {'dataset':>8s} {'baostock':>9s} {'common':>7s} {'Jaccard':>8s}")
        for r in R.itertuples(index=False):
            say(f"    {r.date:12s} {r.ours:>8d} {r.ext:>9d} {r.inter:>7d} {r.jaccard:>8.4f}")
        say("")
        for r in R.itertuples(index=False):
            if r.jaccard < 0.999:
                say(f"    {r.date}: Jaccard {r.jaccard:.4f}")
                say(f"        only in dataset ({len(r.only_ours)} shown): {r.only_ours}")
                say(f"        only in baostock({len(r.only_ext)} shown): {r.only_ext}")
        worst = float(R.jaccard.min())
        say("")
        say(f"    worst Jaccard = {worst:.4f}")
        R.to_csv(OUT / "csi300_pit_baostock.csv", index=False)
    except Exception as e:  # noqa
        say(f"    !! baostock failed: {e!r}")
        worst = float("nan")

    # ---- 4. adjudicate 2021-06-30 ----------------------------------------
    say("")
    say("=" * 116)
    say("[4] ADJUDICATE the 2021-06-30 discrepancy")
    say("=" * 116)
    say("    if the dataset applied the SEPTEMBER rebalance early, the membership")
    say("    should already equal the 2021-09-30 set on 2021-06-30.")
    t6 = pd.Timestamp("2021-06-30")
    t9 = pd.Timestamp("2021-09-30")
    s6 = set(A.loc[(A.start <= t6) & (A.end >= t6), "code"])
    s9 = set(A.loc[(A.start <= t9) & (A.end >= t9), "code"])
    say(f"    dataset 2021-06-30 n={len(s6)}   2021-09-30 n={len(s9)}   "
        f"|symmetric diff| = {len(s6 ^ s9)}")
    # when does the dataset actually change membership around that window?
    window = C[(C >= pd.Timestamp("2021-05-01")) & (C <= pd.Timestamp("2021-10-31"))]
    changes = []
    prev = None
    for d in window:
        cur = set(A.loc[(A.start <= d) & (A.end >= d), "code"])
        if prev is not None and cur != prev:
            changes.append((str(d.date()), len(cur - prev), len(prev - cur)))
        prev = cur
    say(f"    membership changes inside 2021-05..2021-10: {changes}")
    if changes:
        say("    -> a change ON or near 2021-06-30 means the dataset rebalanced then;")
        say("       a change only near 2021-09-30 means it did not.")

    say("")
    say("=" * 116)
    say("VERDICT")
    say("=" * 116)
    ok = (ser.min() >= 298) and (ser.max() <= 300)
    say(f"    per-day count in [298,300] : {ok}")
    say(f"    worst Jaccard vs baostock  : {worst}")
    say(f"    days != 300                : {len(odd)}")

    (OUT / "csi300_pit_audit_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote csi300_pit_audit_console.txt / csi300_pit_baostock.csv")


if __name__ == "__main__":
    main()

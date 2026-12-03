"""
csi300_external_verify.py -- FIXED external verification of csi300.txt vs baostock.

Bug fixed: `query_hs300_stocks` returns rows of the form
    ['<update_date>', '<sh.600000>', '<name>']
i.e. THREE columns, the code is at index 1 (my first attempt read index 0 and
therefore parsed the date as the code).

Also uses the `update_date` column to adjudicate WHEN baostock considers each
review to have taken effect -- this is what decides whether the dataset's
2021-06-30 transition is on time, early, or late.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\csi300_external_verify.py
"""
from __future__ import annotations

import sys
from collections import Counter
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
    say(f"baostock login: {bs.login().error_code}")
    say("=" * 118)
    say("csi300 EXTERNAL VERIFICATION vs baostock query_hs300_stocks")
    say("=" * 118)

    def fetch(d):
        rs = bs.query_hs300_stocks(date=d)
        codes, upd = set(), []
        while rs.error_code == "0" and rs.next():
            row = rs.get_row_data()
            codes.add(b2q(row[1]) if "." in row[1] else row[1].upper())
            upd.append(row[0])
        return codes, upd

    probes = ["2015-06-30", "2018-12-28", "2021-06-30", "2024-06-28", "2026-09-29"]
    say(f"\n  {'date':12s} {'baostock':>9s} {'dataset':>8s} {'common':>7s} {'Jaccard':>8s} "
        f"{'upd_date mode':>14s}")
    rows = []
    for d in probes:
        ext, upd = fetch(d)
        ours_ = ours(d)
        inter = ext & ours_
        j = len(inter) / max(1, len(ext | ours_))
        mode = Counter(upd).most_common(3)
        rows.append(dict(date=d, bs=len(ext), ds=len(ours_), common=len(inter), jaccard=j,
                         only_ds=sorted(ours_ - ext), only_bs=sorted(ext - ours_),
                         upd_modes=mode))
        say(f"  {d:12s} {len(ext):>9d} {len(ours_):>8d} {len(inter):>7d} {j:>8.4f} "
            f"{str(mode[:2]):>14s}")
    R = pd.DataFrame([{k: v for k, v in r.items() if k not in ("only_ds", "only_bs")}
                      for r in rows])
    worst = float(R.jaccard.min())
    mean_j = float(R.jaccard.mean())
    say("")
    say(f"  worst Jaccard = {worst:.4f}    mean = {mean_j:.4f}")
    say(f"  data-builder's reference: 42 sampled days, 32 exact, Jaccard 0.9839")
    for r in rows:
        if r["jaccard"] < 0.999:
            say("")
            say(f"  {r['date']}: Jaccard {r['jaccard']:.4f}   "
                f"only_dataset={len(r['only_ds'])}  only_baostock={len(r['only_bs'])}")
            say(f"     only in dataset  : {r['only_ds'][:8]}")
            say(f"     only in baostock : {r['only_bs'][:8]}")

    # ---- adjudicate the June-2021 timing using update_date ---------------
    say("")
    say("=" * 118)
    say("ADJUDICATION of the 2021-06-30 transition using baostock's `update_date`")
    say("=" * 118)
    say("    CSI300's June review is effective at the open of the first trading day")
    say("    after the second Friday of June.  In 2021 the second Friday was 06-11,")
    say("    so the effective date should be 2021-06-14 (Mon).")
    ext, upd = fetch("2021-06-30")
    cnt = Counter(upd)
    say(f"    baostock constituent `update_date` distribution on 2021-06-30 (top 6):")
    for k, v in cnt.most_common(6):
        say(f"       {k}: {v}")
    junio = sorted({u for u in upd if u >= "2021-06-01"})
    say(f"    update_date values in 2021-06 or later: {junio}")
    ours6 = ours("2021-06-30")
    # which of the newly-added names (per baostock) does the dataset show, and when?
    newly = {b2q(c) if "." in c else c for c, u in zip([], [])}  # placeholder
    say("")
    say("    dataset transition date(s) in 2021-06..2021-07:")
    C = pd.to_datetime([x.strip() for x in open(D / "calendars" / "day.txt") if x.strip()])
    win = C[(C >= pd.Timestamp("2021-06-01")) & (C <= pd.Timestamp("2021-07-31"))]
    trans = [str(win[i].date()) for i in range(1, len(win)) if ours(win[i]) != ours(win[i - 1])]
    say(f"       {trans}")

    # ---- cadence ---------------------------------------------------------
    say("")
    say("=" * 118)
    say("REVIEW CADENCE (CSI300 is semi-annual: June + December)")
    say("=" * 118)
    allc = C[(C >= pd.Timestamp("2013-01-01")) & (C <= pd.Timestamp("2026-09-29"))]
    changes = []
    for i in range(1, len(allc)):
        a, b = ours(allc[i - 1]), ours(allc[i])
        if a != b:
            changes.append(str(allc[i].date()))
    by_year = {}
    for d in changes:
        by_year.setdefault(d[:4], []).append(d)
    say(f"    total changes 2013-2026: {len(changes)}")
    for y in sorted(by_year):
        say(f"      {y}: {len(by_year[y])}  {by_year[y]}")
    say("    -> semi-annual = 2/year.  2015 shows 4 (the 2015 index reform).")

    say("")
    say("=" * 118)
    say(f"VERDICT: worst Jaccard = {worst:.4f}  ->  "
        f"{'PASS (>=0.95)' if worst >= 0.95 else ('REVIEW (0.90-0.95)' if worst >= 0.90 else 'FAIL (<0.90)')}")
    say("=" * 118)
    bs.logout()
    R.to_csv(OUT / "csi300_external_verify.csv", index=False)
    (OUT / "csi300_external_verify_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote csi300_external_verify_console.txt / .csv")


if __name__ == "__main__":
    main()

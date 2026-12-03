"""Quick PIT check of the shipped csi300 universe vs the panel actually used."""
import sys, os, pickle
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np

WS = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化"
INST = os.path.join(WS, r"data\qlib\cn_data\instruments\csi300.txt")
ART = os.path.join(WS, r"experiments\csi300_alpha158_lightgbm\mlruns\1\37e3f6fe7cf24ba0b9de813b0b4727d8\artifacts")

rows = []
for line in open(INST):
    p = line.strip().split("\t")
    if len(p) == 3:
        rows.append((p[0], pd.Timestamp(p[1]), pd.Timestamp(p[2])))
df = pd.DataFrame(rows, columns=["code", "start", "end"])
print(f"csi300.txt: {len(df)} rows, {df.code.nunique()} unique codes")
print("date span:", df.start.min().date(), "->", df.end.max().date())
print("rows ending before 2017:", int((df.end < "2017-01-01").sum()))
print("rows starting after 2017:", int((df.start > "2017-01-01").sum()))

pred = pickle.load(open(os.path.join(ART, "pred.pkl"), "rb"))
days = sorted(set(pred.index.get_level_values(0)))
print(f"\npanel days: {len(days)}  {days[0].date()} -> {days[-1].date()}")
active = [int(((df.start <= d) & (df.end >= d)).sum()) for d in days]
print("csi300.txt active members/day: min=%d max=%d mean=%.2f" % (min(active), max(active), np.mean(active)))
cnt = pred.groupby(level=0).size()
print("panel names/day: min=%d max=%d" % (cnt.min(), cnt.max()))

# per-day set comparison
mismatch = []
for d in days:
    want = set(df.loc[(df.start <= d) & (df.end >= d), "code"])
    have = set(pred.xs(d, level=0).index)
    if want != have:
        mismatch.append((d, len(want - have), len(have - want)))
print(f"\ndays where panel != PIT csi300 membership: {len(mismatch)} / {len(days)}")
for m in mismatch[:8]:
    print("   ", m[0].date(), "missing_from_panel=", m[1], "extra_in_panel=", m[2])
if mismatch:
    d, a, b = mismatch[0]
    want = set(df.loc[(df.start <= d) & (df.end >= d), "code"])
    have = set(pred.xs(d, level=0).index)
    print("   example missing:", sorted(want - have)[:10])
    print("   example extra  :", sorted(have - want)[:10])

# D3 detector applied to the real file
sys.path.insert(0, os.path.join(WS, "experiments", "audit"))
from leak_tests import universe_pit_probe, _universe_pit_ok, _universe_survivorship_BAD, _universe_current_only_BAD

insts = [{"code": r.code, "start": r.start, "end": r.end} for r in df.itertuples()]
probe = [pd.Timestamp(x) for x in
         ("2010-06-30", "2013-06-28", "2016-06-30", "2017-06-30", "2018-12-28", "2019-06-28", "2020-06-30")]
print("\n[D3] applied to the REAL csi300.txt")
for impl, nm in ((_universe_pit_ok, "PIT(start<=d<=end)"),):
    v, d = universe_pit_probe(impl, insts, probe)
    print(f"   {nm:22s} -> {v}  violations={d['n_violations']}")
print("   (the detector is trivially GREEN on the raw file because the file IS the PIT source;")
print("    the real question is whether anything downstream backfills survivors -- checked above.)")

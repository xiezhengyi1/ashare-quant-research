import sys, os, pickle, datetime
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
import numpy as np

ART = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\experiments\csi300_alpha158_lightgbm\mlruns\1\37e3f6fe7cf24ba0b9de813b0b4727d8\artifacts"
pred = pickle.load(open(os.path.join(ART, "pred.pkl"), "rb"))
label = pickle.load(open(os.path.join(ART, "label.pkl"), "rb"))
ic_ref = pickle.load(open(os.path.join(ART, "sig_analysis", "ic.pkl"), "rb"))
ric_ref = pickle.load(open(os.path.join(ART, "sig_analysis", "ric.pkl"), "rb"))

print("pred.index.names      :", pred.index.names)
print("label.index.names     :", label.index.names)
print("ic_ref.index.name     :", ic_ref.index.name)
print("n ic_ref              :", len(ic_ref), " nan:", int(ic_ref.isna().sum()))
print("MEAN(ic.pkl)          :", repr(float(ic_ref.mean())))
print("STD(ic.pkl,ddof=1)    :", repr(float(ic_ref.std(ddof=1))))
print("MEAN/STD              :", repr(float(ic_ref.mean() / ic_ref.std(ddof=1))))
print("MEAN(ric.pkl)         :", repr(float(ric_ref.mean())))
print("ric MEAN/STD          :", repr(float(ric_ref.mean() / ric_ref.std(ddof=1))))
print()
print("MLFLOW LOGGED         : IC=0.046383610278057034 ICIR=0.377918650030941 "
      "RIC=0.048605237060420525 RICIR=0.40380653558490237")
print()
print("=> ic.pkl-implied == logged ?  IC:", np.isclose(ic_ref.mean(), 0.046383610278057034),
      " ICIR:", np.isclose(ic_ref.mean() / ic_ref.std(ddof=1), 0.377918650030941))

# now run qlib's OWN function on the SAME pkls
from qlib.contrib.eva.alpha import calc_ic
ic2, ric2 = calc_ic(pred.iloc[:, 0], label.iloc[:, 0])
print()
print("qlib.contrib.eva.alpha.calc_ic on the same pkls:")
print("   IC   =", repr(float(ic2.mean())), "  ICIR =", repr(float(ic2.mean() / ic2.std())))
print("   RIC  =", repr(float(ric2.mean())), "  RICIR=", repr(float(ric2.mean() / ric2.std())))
print("   identical to ic.pkl :", bool(np.allclose(ic2.to_numpy(), ic_ref.to_numpy())))


# ---- search for an alignment/variant that reproduces the logged numbers ----
print()
print("=" * 78)
print("HYPOTHESIS SEARCH: which transform reproduces IC=0.0463836 ?")
print("=" * 78)
target_ic, target_ric = 0.046383610278057034, 0.048605237060420525
target_icir, target_ricir = 0.377918650030941, 0.40380653558490237

df = pd.DataFrame({"pred": pred.iloc[:, 0], "label": label.iloc[:, 0]})
dates = df.index.get_level_values(0)
insts = df.index.get_level_values(1)

# daily return of the label instrument, computed from label itself is not enough.
# Build candidate label series by shifting the label within each instrument.
def per_inst_shift(s, k, dates, insts):
    tmp = pd.DataFrame({"v": s.to_numpy(), "d": dates.to_numpy(), "i": insts.to_numpy()})
    tmp = tmp.sort_values(["i", "d"])
    tmp["v"] = tmp.groupby("i")["v"].shift(k)
    tmp = tmp.sort_index()
    return pd.Series(tmp["v"].to_numpy(), index=s.index)


cands = {}
cands["as_is"] = df["label"]
for k in (-3, -2, -1, 1, 2, 3):
    cands[f"label_shift{k}"] = per_inst_shift(df["label"], k, dates, insts)

for name, lab in cands.items():
    p = pd.DataFrame({"pred": df["pred"], "label": lab}).dropna()
    ic = p.groupby(level=0, group_keys=False).apply(lambda g: g["pred"].corr(g["label"]))
    ric = p.groupby(level=0, group_keys=False).apply(lambda g: g["pred"].corr(g["label"], method="spearman"))
    icir = ic.mean() / ic.std(ddof=1)
    ricir = ric.mean() / ric.std(ddof=1)
    flag = "  <<<< MATCH" if abs(ic.mean() - target_ic) < 1e-6 or abs(icir - target_icir) < 1e-6 else ""
    print(f"  {name:16s} IC={ic.mean(): .6f} ICIR={icir: .6f} RIC={ric.mean(): .6f} RICIR={ricir: .6f}{flag}")

# pooled (not per-day)
p = df.dropna()
print(f"  {'pooled_all':16s} IC={p['pred'].corr(p['label']): .6f} "
      f"RIC={p['pred'].corr(p['label'], method='spearman'): .6f}")

# per-instrument time-series IC
ts_ic = p.groupby(level=1).apply(lambda g: g["pred"].corr(g["label"]))
print(f"  {'per_instrument':16s} meanIC={ts_ic.mean(): .6f}  std={ts_ic.std():.6f}")

# IC computed on label rank-sum style
print()
print("targets:", target_ic, target_icir, target_ric, target_ricir)

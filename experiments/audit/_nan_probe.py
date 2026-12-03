import sys, os, pickle
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np

ART = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\experiments\csi300_alpha158_lightgbm\mlruns\1\37e3f6fe7cf24ba0b9de813b0b4727d8\artifacts"
pred = pickle.load(open(os.path.join(ART, "pred.pkl"), "rb"))
label = pickle.load(open(os.path.join(ART, "label.pkl"), "rb"))
ic_ref = pickle.load(open(os.path.join(ART, "sig_analysis", "ic.pkl"), "rb"))

print("pred NaN:", int(pred.iloc[:, 0].isna().sum()), " label NaN:", int(label.iloc[:, 0].isna().sum()))
print("label dtype:", label.iloc[:, 0].dtype, " pred dtype:", pred.iloc[:, 0].dtype)
nn = label.iloc[:, 0].isna()
print("label NaN by year:", nn.groupby(nn.index.get_level_values(0).year).sum().to_dict())
print("days containing >=1 NaN label:", int(nn.groupby(level=0).any().sum()), "of", int(label.index.get_level_values(0).nunique()))
print("ic.pkl NaN days:", int(ic_ref.isna().sum()))
print("ic.pkl NaN dates:", [str(d.date()) for d in ic_ref.index[ic_ref.isna()]])
print()
print("label describe:")
print(label.iloc[:, 0].describe())
print()
print("lab stats:", float(label.iloc[:,0].min()), float(label.iloc[:,0].max()))
print()
print("=== elementwise compare: my hand-rolled (naive, NaN-poisoning) vs ic.pkl ===")

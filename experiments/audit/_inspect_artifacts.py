"""Independent inspection of baseline mlruns artifacts. READ-ONLY on experiment dir."""
import os, sys, pickle
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ART = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\experiments\csi300_alpha158_lightgbm\mlruns\1\37e3f6fe7cf24ba0b9de813b0b4727d8\artifacts"


def load(rel):
    with open(os.path.join(ART, rel), "rb") as f:
        return pickle.load(f)


def desc(name, obj):
    print("=" * 70)
    print(f"### {name}")
    print("type:", type(obj))
    if isinstance(obj, pd.DataFrame):
        print("shape:", obj.shape)
        print("index:", type(obj.index), obj.index[:3].tolist() if len(obj) else None, "...",
              obj.index[-3:].tolist() if len(obj) else None)
        print("columns:", list(obj.columns)[:20], "n=", len(obj.columns))
        print(obj.head(5))
        print("dtypes:", dict(obj.dtypes.astype(str).value_counts()))
    elif isinstance(obj, pd.Series):
        print("len:", len(obj), "name:", obj.name)
        print("index:", obj.index[:5].tolist(), "...", obj.index[-5:].tolist())
        print(obj.head(10))
    elif isinstance(obj, dict):
        print("keys:", list(obj.keys())[:40])
        for k, v in list(obj.items())[:12]:
            print(f"  - {k}: {type(v)} ", end="")
            if isinstance(v, (pd.DataFrame, pd.Series)):
                print("shape=", getattr(v, "shape", len(v)), "index0=", v.index[:2].tolist())
            else:
                print(repr(v)[:200])
    else:
        print(repr(obj)[:800])


p = load("pred.pkl")
desc("pred.pkl", p)
l = load("label.pkl")
desc("label.pkl", l)

rep = load("portfolio_analysis/report_normal_1day.pkl")
desc("report_normal_1day.pkl", rep)
pos = load("portfolio_analysis/positions_normal_1day.pkl")
desc("positions_normal_1day.pkl", pos)
ind = load("portfolio_analysis/indicators_normal_1day.pkl")
desc("indicators_normal_1day.pkl", ind)
pa = load("portfolio_analysis/port_analysis_1day.pkl")
print("=" * 70)
print("port_analysis_1day.pkl raw (no desc):", type(pa))
try:
    print(pa.decode("utf-8")[:3000])
except Exception:
    print(repr(pa)[:2000])

ic = load("sig_analysis/ic.pkl")
desc("ic.pkl", ic)
ric = load("sig_analysis/ric.pkl")
desc("ric.pkl", ric)

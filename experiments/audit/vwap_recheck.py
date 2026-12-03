"""Corrected VWAP consistency check: `vwap` lives in ADJUSTED space, so real VWAP = vwap/factor."""
import struct, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
D = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\data\qlib\cn_data_v2")
C = pd.to_datetime([x.strip() for x in open(D / "calendars" / "day.txt") if x.strip()])


def rd(code, f):
    p = D / "features" / code.lower() / f"{f}.day.bin"
    if not p.exists():
        return None
    raw = p.read_bytes()
    st = int(struct.unpack("<f", raw[:4])[0]); n = (len(raw) - 4) // 4
    return pd.Series(np.frombuffer(raw[4:4 + 4 * n], dtype="<f4").astype(float), index=C[st: st + n])


feats = sorted(p.name for p in (D / "features").iterdir() if p.is_dir())
rng = np.random.default_rng(31415)
sample = list(rng.choice(feats, size=250, replace=False))

rows, bad_names = [], []
for code in sample:
    d = {}
    for f in ("open", "high", "low", "close", "vwap", "volume", "amount", "factor"):
        s = rd(code, f)
        if s is not None:
            d[f] = s
    if len(d) < 8:
        continue
    df = pd.DataFrame(d).dropna()
    df = df[df["high"] > 0]
    if len(df) < 100:
        continue
    real_vwap = df["vwap"] / df["factor"]                     # adjusted -> real
    turn_vwap = (df["amount"] * 1000.0) / (df["volume"] * 100.0 * df["factor"])
    rel = ((real_vwap - turn_vwap).abs() / real_vwap)
    tol = 1e-4 * df["high"]
    inside = ((df["vwap"] >= df["low"] - tol) & (df["vwap"] <= df["high"] + tol))
    rows.append(dict(code=code, n=len(df), v3_median=float(rel.median()),
                     v3_p95=float(rel.quantile(.95)), v3_max=float(rel.max()),
                     inside=float(inside.mean()),
                     vs_close=float(((df["vwap"] - df["close"]).abs() / df["close"]).median())))
    if inside.mean() < 0.99:
        bad_names.append((code, float(inside.mean()), len(df),
                          float(((df["vwap"] - df["low"]).min())), float(((df["vwap"] - df["high"]).max()))))

R = pd.DataFrame(rows)
print("=" * 110)
print("VWAP CORRECTED CHECK  (real_vwap = vwap/factor  vs  amount*1000/(volume*100*factor))")
print("=" * 110)
print(f"  instruments: {len(R)}   bars: {int(R.n.sum()):,}")
print()
print(f"  V3' |real_vwap - turnover/real_shares| / real_vwap :")
print(f"        median over names = {R.v3_median.median():.6f}")
print(f"        p95 over names    = {R.v3_median.quantile(.95):.6f}")
print(f"        worst name median = {R.v3_median.max():.6f}")
print(f"        names with median < 1%  = {int((R.v3_median < 0.01).sum())}/{len(R)}")
print(f"        names with median < 5%  = {int((R.v3_median < 0.05).sum())}/{len(R)}")
print()
print(f"  V1' vwap inside [low, high]  : names at 100% = {int((R.inside > 0.99999).sum())}/{len(R)}")
print(f"      median inside fraction   = {R.inside.median():.6f}")
print(f"  V5' median |vwap-close|/close: median over names = {R.vs_close.median():.6f} "
      f"(p10 {R.vs_close.quantile(.1):.6f}  p90 {R.vs_close.quantile(.9):.6f})")
print()
print("  names where vwap leaves [low, high]:")
for c, frac, n, dmin, dmax in sorted(bad_names, key=lambda x: x[1])[:12]:
    print(f"    {c:12s} inside_frac={frac:.4f}  bars={n:5d}  min(vwap-low)={dmin: .4f}  max(vwap-high)={dmax: .4f}")
print()
ok = (R.v3_median.median() < 0.05) and (R.inside.median() > 0.99)
print(f"  VERDICT: {'VWAP IS AUTHENTIC' if ok else '*** VWAP SUSPECT ***'}")
print("  interpretation: V3' ~ 0 means the vwap field is exactly reproducible from")
print("  the turnover and volume fields -> it is a real intraday VWAP, not a formula.")
R.to_csv(Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\experiments\audit\vwap_probe.csv"), index=False)

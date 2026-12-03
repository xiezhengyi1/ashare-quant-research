"""Answer data-builder's convergence question: med(SH600728, 2005-01-04) etc."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
from quantlab.config import DATA_V2  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

panel = Panel(DATA_V2)
C = panel.calendar
T = pd.Timestamp("2005-01-04")
k = C.searchsorted(T, side="right")
w0 = max(0, k - 60)
print(f"target date {T.date()}   calendar idx k={k}   window rows [{w0}, {k-1}]  n={k-w0}")

# candidate universe = all feature dirs except the 6 index series
allcodes = sorted(p.name.upper() for p in (DATA_V2 / "features").iterdir() if p.is_dir())
print(f"all feature dirs: {len(allcodes)}")

close = panel.load("close", codes=allcodes, start=C[0], end=T)
factor = panel.load("factor", codes=allcodes, start=C[0], end=T)
vol = panel.load("volume", codes=allcodes, start=C[0], end=T)
amt = close * vol * panel.volume_scale()
raw = close / factor
print(f"panel at {T.date()}: {close.shape}  last row={close.index[-1].date()}")
print(f"amount scale = {panel.volume_scale()}")

S = close.notna().to_numpy()
first = np.where(S.any(axis=0), S.argmax(axis=0), 10 ** 9)
age = (k - 1) - first
ok = S[-1].copy() & (age >= 249)
ok &= np.nan_to_num(raw.iloc[-1].to_numpy(), nan=-1.0) >= 1.0
ok &= np.nan_to_num(amt.iloc[-1].to_numpy(), nan=0.0) > 0
print(f"candidate count after filters (mine) = {int(ok.sum())}   [data-builder: 1241]")

with np.errstate(all="ignore"):
    med = np.nanmedian(amt.iloc[w0:k].to_numpy(), axis=0)

for code in ("SH600728", "SH600571"):
    if code in close.columns:
        j = close.columns.get_loc(code)
        print(f"  med({code}, {T.date()}) = {med[j]:.2f}   age={age[j]}  "
              f"raw_close={raw.iloc[-1, j]}  filters: traded={bool(S[-1, j])} "
              f"price_ok={bool(np.nan_to_num(raw.iloc[-1, j], nan=-1) >= 1)}  "
              f"age_ok={bool(age[j] >= 249)}")
    else:
        print(f"  {code}: NOT in my panel columns")

cand = np.flatnonzero(ok)
kk = int(cand.size * 0.30)
print(f"k = int({cand.size} * 0.30) = {kk}")
order = cand[np.argsort(med[cand], kind="stable")]
kept = order[kk:]
lk = med[kept]
fin = np.isfinite(lk)
ranked = np.concatenate([kept[fin][np.argsort(-lk[fin], kind="stable")], kept[~fin]])
print(f"after 30% cut: {kept.size} names; top300 threshold = {lk[np.argsort(-lk[fin], kind='stable')][299]:.2f}")
print(f"rank of SH600728 in my ranking = {list(ranked).index(close.columns.get_loc('SH600728')) + 1 if 'SH600728' in close.columns and close.columns.get_loc('SH600728') in ranked else 'n/a'}")
print()
print("  file/day-300 line: the 300th selected med =", f"{lk[np.argsort(-lk[fin], kind='stable')][299]:.2f}")
print("  my selected set size =", len(ranked[:300]))

"""Focused external re-verification of Panel.amount() after the Lead's fix."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
from quantlab.config import DATA_LEGACY, DATA_V2
from quantlab.core.io import Panel

p_leg, p_v2 = Panel(DATA_LEGACY), Panel(DATA_V2)
print("volume_scale: legacy =", p_leg.volume_scale(), " v2 =", p_v2.volume_scale())

import baostock as bs
bs.login()
pairs = [("sh600000", "2020-09-01"), ("sh600000", "2024-06-03"), ("sz000001", "2024-06-03"),
         ("sz300750", "2024-06-03"), ("sh601318", "2020-09-01"), ("sz002594", "2026-09-29"),
         ("sh600519", "2025-06-03"), ("sz000858", "2023-09-04")]
rows = []
for code, d in pairs:
    rs = bs.query_history_k_data_plus(f"{code[:2]}.{code[2:]}", "date,close,amount",
                                      start_date=d, end_date=d, frequency="d", adjustflag="3")
    ext_am = ext_cl = None
    while rs.error_code == "0" and rs.next():
        r = rs.get_row_data()
        ext_cl, ext_am = float(r[1] or 0), float(r[2] or 0)
    if not ext_am:
        print(f"  (baostock returned nothing for {code} {d})")
        continue
    t = pd.Timestamp(d)
    rec = {"code": code, "date": d, "ext_close": ext_cl, "ext_amount_cny": ext_am}
    for tag, p in (("legacy", p_leg), ("v2", p_v2)):
        try:
            a = p.amount(codes=[code], start=t, end=t)
            c = p.load("close", codes=[code], start=t, end=t)
            f = p.load("factor", codes=[code], start=t, end=t)
            rec[f"{tag}_amount"] = float(a.iloc[0, 0]) if len(a) else np.nan
            rec[f"{tag}_rawclose"] = float((c / f).iloc[0, 0]) if len(c) else np.nan
        except Exception as e:  # noqa
            rec[f"{tag}_amount"] = np.nan
            rec[f"{tag}_rawclose"] = np.nan
    rows.append(rec)
bs.logout()

df = pd.DataFrame(rows)
df["legacy_ratio"] = df.legacy_amount / df.ext_amount_cny
df["v2_ratio"] = df.v2_amount / df.ext_amount_cny
df["v2_price_err"] = (df.v2_rawclose - df.ext_close).abs() / df.ext_close
print()
print(df[["code", "date", "ext_close", "ext_amount_cny", "legacy_amount", "legacy_ratio",
          "v2_amount", "v2_ratio", "v2_price_err"]].to_string(index=False))
print()
print(f"  v2  close/factor vs external raw close : max rel err = {df.v2_price_err.max():.2e}")
print(f"  v2  Panel.amount() vs external turnover: median ratio = {df.v2_ratio.median():.6f}  "
      f"min = {df.v2_ratio.min():.6f}  max = {df.v2_ratio.max():.6f}")
print(f"  legacy Panel.amount() vs external      : median ratio = {df.legacy_ratio.median():.6f}")
ok = bool((df.v2_ratio.sub(1).abs() < 0.05).all())
print(f"  VERDICT: {'PASS' if ok else '*** FAIL ***'}  (v2 within +/-5% of external turnover)")
df.to_csv(WS / "experiments/audit/verify_fixes_amount.csv", index=False)
print("wrote verify_fixes_amount.csv")

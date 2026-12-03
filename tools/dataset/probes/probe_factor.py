# -*- coding: utf-8 -*-
"""验证复权约定：factor = fqt2_close / fqt0_close；并核对 Lead 给出的 SH600000 数值。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from em_api import EMClient, kline_url  # noqa: E402

c = EMClient()


def rows(code, fqt, beg="19900101"):
    j = c.get_json(kline_url(code, fqt, beg=beg))
    d = j.get("data") or {}
    out = {}
    for line in d.get("klines") or []:
        p = line.split(",")
        out[p[0]] = p
    return d.get("name"), out


for code, beg in [("SH600000", "19900101"), ("SZ000001", "19900101")]:
    n0, r0 = rows(code, 0, beg)
    n2, r2 = rows(code, 2, beg)
    print(f"\n=== {code} name={n0!r} n0={len(r0)} n2={len(r2)} same_dates={set(r0)==set(r2)} ===")
    both = sorted(set(r0) & set(r2))
    print("first date:", both[0], " fqt0:", r0[both[0]], "\n             fqt2:", r2[both[0]])
    print("last  date:", both[-1], " fqt0:", r0[both[-1]], "\n             fqt2:", r2[both[-1]])
    for d in ["2020-09-25", "2026-09-29", "2026-09-30"]:
        if d in r0 and d in r2:
            raw_c, adj_c = float(r0[d][2]), float(r2[d][2])
            print(f"  {d} raw_close={raw_c:.4f} adj_close={adj_c:.4f} factor={adj_c/raw_c:.6f} "
                  f"vol0={r0[d][5]} vol2={r2[d][5]} amt0={r0[d][6]}")
            # 验证 amount / (vol*100) == price
            print(f"       amount/raw_price={float(r0[d][6])/(raw_c*1):,.0f}  raw_vol_shares={int(r0[d][5])*100:,} "
                  f" amt/(vol*100)={float(r0[d][6])/(int(r0[d][5])*100):.4f}")

# Lead 给出的旧 dump 数值核对
print("\n=== 旧 dump SH600000 2020-09-25: real=9.47 close=7.414077 factor=0.782901 vol=68,886,360 ===")
n0, r0 = rows("SH600000", 0, "20200920")
n2, r2 = rows("SH600000", 2, "20200920")
d = "2020-09-25"
print("fqt0:", r0.get(d), "fqt2:", r2.get(d))
raw_c = float(r0[d][2]); adj_c = float(r2[d][2])
print(f"EM: raw={raw_c} adj={adj_c} factor={adj_c/raw_c:.6f}")
print(f"旧dump: 9.47 * 0.782901 = {9.47*0.782901:.6f}  (说明旧 dump close=前复权价, factor=close/real)")
print(f"EM 口径 close=后复权价={adj_c}, factor=adj/raw={adj_c/raw_c:.6f}, raw=close/factor={adj_c/(adj_c/raw_c):.4f}")
em_adj_vol = int(r0[d][5]) * 100 / (adj_c / raw_c)
print(f"EM 口径 adj_volume = {int(r0[d][5])*100:,} / {adj_c/raw_c:.6f} = {em_adj_vol:,.0f}")
print(f"旧 dump volume = 68,886,360  -> 比值 {em_adj_vol/68886360:.6f}")

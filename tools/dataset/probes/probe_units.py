# -*- coding: utf-8 -*-
"""测定 cn_data_v2 各字段的精确口径（单位/恒等式），以 baostock 不复权数据为基准。

待验证假设:
  H1: raw_close      == $close / $factor
  H2: raw_shares     == $volume * $factor * 100          (即 $volume 单位=手, 已按 factor 调整)
  H3: raw_amount     == $amount * 1000                    (Wind amt 单位=千元)
  H4: $vwap*$volume  ~= raw_amount/100  (= raw_price*raw_lots)
  H5: $change        == baostock pctChg/100               (比率, 非百分比)
"""
from __future__ import annotations

import os
import sys
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
QLIB_DIR = os.path.join(ROOT, "data", "qlib", "cn_data_v2")

import qlib  # noqa: E402
from qlib.constant import REG_CN  # noqa: E402
from qlib.data import D  # noqa: E402
import baostock as bs  # noqa: E402

qlib.init(provider_uri=QLIB_DIR, region=REG_CN, expression_cache=None, dataset_cache=None,
          logging_level="ERROR")


def bs_code(code: str) -> str:
    return code[:2].lower() + "." + code[2:]


lg = bs.login()
print("bs login:", lg.error_code, lg.error_msg)

CODES = ["SH600000", "SZ000001", "SZ300750", "SH601318", "SH688111", "SZ002415",
         "SH600519", "SZ000651"]
DATES = [("2026-09-21", "2026-09-29"), ("2024-06-03", "2024-06-14"),
         ("2021-03-01", "2021-03-12"), ("2018-09-03", "2018-09-14")]

print(f"\n{'code':10s} {'date':11s} {'raw_close':>10s} {'close/fac':>10s} {'H1relerr':>10s} "
      f"{'raw_shares':>14s} {'vol*fac*100':>14s} {'H2relerr':>10s} {'raw_amt':>16s} "
      f"{'amount*1000':>16s} {'H3relerr':>10s}")
stats = {k: [] for k in ["H1", "H2", "H3", "H4", "H5"]}
for code in CODES:
    for s, e in DATES:
        try:
            rs = bs.query_history_k_data_plus(
                bs_code(code), "date,open,high,low,close,preclose,volume,amount,pctChg",
                start_date=s, end_date=e, frequency="d", adjustflag="3")
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
        except Exception as ex:  # noqa: BLE001
            print(f"{code} bs FAIL {ex}")
            continue
        if not rows:
            continue
        try:
            df = D.features([code], ["$close", "$factor", "$volume", "$amount", "$vwap", "$change"],
                            start_time=s, end_time=e)
        except Exception as ex:  # noqa: BLE001
            print(f"{code} qlib FAIL {ex}")
            continue
        df = df.reset_index()
        df["d"] = df["datetime"].astype(str).str[:10]
        mp = {r["d"]: r for _, r in df.iterrows()}
        for r in rows:
            d, o, h, low, cl, pre, vol, amt, pct = r
            if d not in mp:
                continue
            q = mp[d]
            try:
                raw_c = float(cl)
                raw_v = float(vol)
                raw_a = float(amt)
            except ValueError:
                continue
            h1 = abs(q["$close"] / q["$factor"] - raw_c) / raw_c
            h2 = abs(q["$volume"] * q["$factor"] * 100 - raw_v) / raw_v if raw_v else float("nan")
            h3 = abs(q["$amount"] * 1000 - raw_a) / raw_a if raw_a else float("nan")
            h4 = abs(q["$vwap"] * q["$volume"] - raw_a / 100) / (raw_a / 100) if raw_a else float("nan")
            h5 = abs(q["$change"] - (float(pct) / 100 if pct else 0.0))
            for k, v in zip("H1 H2 H3 H4 H5".split(), [h1, h2, h3, h4, h5]):
                if v == v:
                    stats[k].append(v)
            if len(stats["H1"]) <= 14:
                print(f"{code:10s} {d:11s} {raw_c:10.4f} {q['$close']/q['$factor']:10.4f} {h1:10.2e} "
                      f"{raw_v:14,.0f} {q['$volume']*q['$factor']*100:14,.0f} {h2:10.2e} "
                      f"{raw_a:16,.0f} {q['$amount']*1000:16,.0f} {h3:10.2e}")

print("\n=== 相对误差统计 (n, 中位数, 95分位, 最大值) ===")
for k in ["H1", "H2", "H3", "H4", "H5"]:
    v = sorted(stats[k])
    if not v:
        print(f"  {k}: no data")
        continue
    n = len(v)
    print(f"  {k}: n={n:4d} med={v[n//2]:.3e} p95={v[int(n*0.95)]:.3e} max={v[-1]:.3e}")

bs.logout()

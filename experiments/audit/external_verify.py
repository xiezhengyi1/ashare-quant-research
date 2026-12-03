"""
external_verify.py -- independent external verification of cn_data_v2 fields.

Tries (in order) Eastmoney push2his -> baostock -> Yahoo chart, and reports which
source actually answered.  Compares raw close, volume and turnover for a set of
stock/day pairs against the .bin files.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\external_verify.py
"""
from __future__ import annotations

import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
D = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\data\qlib\cn_data_v2")
OUT = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化\experiments\audit")
C = pd.to_datetime([x.strip() for x in open(D / "calendars" / "day.txt") if x.strip()])


def rd(code, field):
    p = D / "features" / code.lower() / f"{field}.day.bin"
    if not p.exists():
        return None
    raw = p.read_bytes()
    st = int(struct.unpack("<f", raw[:4])[0])
    n = (len(raw) - 4) // 4
    return pd.Series(np.frombuffer(raw[4:4 + 4 * n], dtype="<f4").astype(float), index=C[st: st + n])


def em_kline(code, beg="20190101", end="20261231", fqt=0):
    """Eastmoney daily kline.  secid prefix: SH=1, SZ=0, BJ=0."""
    mkt = "1" if code[:2] in ("SH", "sh") else "0"
    num = code[2:]
    url = ("https://push2his.eastmoney.com/api/qt/stock/kline/get"
           f"?secid={mkt}.{num}&fields1=f1,f2,f3&fields2=f51,f52,f53,f54,f55,f56,f57"
           f"&klt=101&fqt={fqt}&beg={beg}&end={end}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        j = json.loads(r.read().decode("utf-8"))
    kl = (j.get("data") or {}).get("klines") or []
    rows = []
    for s in kl:
        p = s.split(",")
        rows.append((p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[6])))
    return pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume", "amount"])


def main():
    print("=" * 110)
    print("EXTERNAL VERIFICATION of data/qlib/cn_data_v2")
    print("=" * 110)
    codes = ["sh600000", "sz000001", "sz300750", "sh601318", "sz002594"]
    src_used = None
    ext: dict[str, pd.DataFrame] = {}
    for c in codes:
        try:
            df = em_kline(c)
            if len(df):
                df["date"] = pd.to_datetime(df["date"])
                ext[c] = df.set_index("date")
                src_used = "eastmoney push2his (fqt=0, unadjusted)"
            print(f"  fetched {c}: {len(df)} bars  {df['date'].iloc[0].date()} .. {df['date'].iloc[-1].date()}")
        except Exception as e:  # noqa
            print(f"  !! eastmoney failed for {c}: {e!r}")
        time.sleep(0.4)

    if not ext:
        print("\n  eastmoney unreachable; trying baostock ...")
        try:
            import baostock as bs
            lg = bs.login()
            print("  baostock login:", lg.error_code, lg.error_msg)
            for c in codes:
                rs = bs.query_history_k_data_plus(
                    f"{c[:2]}.{c[2:]}", "date,open,close,high,low,volume,amount",
                    start_date="2019-01-01", end_date="2026-12-31", frequency="d", adjustflag="3")
                rows = []
                while rs.error_code == "0" and rs.next():
                    rows.append(rs.get_row_data())
                if rows:
                    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume", "amount"])
                    df["date"] = pd.to_datetime(df["date"])
                    for col in ["open", "close", "high", "low", "volume", "amount"]:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                    ext[c] = df.set_index("date")
                    src_used = "baostock (adjustflag=3, unadjusted)"
            bs.logout()
        except Exception as e:  # noqa
            print(f"  !! baostock failed: {e!r}")

    print(f"\n  SOURCE USED: {src_used}")
    print()
    print("  " + "-" * 104)
    print(f"  {'code':10s} {'date':11s} {'ext_raw':>9s} {'close/factor':>13s} "
          f"{'ratio':>8s} | {'ext_vol(sh)':>13s} {'vol_stored':>12s} {'ratio':>8s} | "
          f"{'ext_amount':>14s} {'close*vol':>12s} {'x100':>12s}")
    print("  " + "-" * 104)
    recs = []
    for c in codes:
        if c not in ext:
            continue
        cl = rd(c, "close")
        fa = rd(c, "factor")
        vo = rd(c, "volume")
        am = rd(c, "amount")
        e = ext[c]
        for d in ["2020-09-01", "2024-06-03", "2026-09-29"]:
            t = pd.Timestamp(d)
            if t not in e.index or t not in cl.index:
                continue
            er, ev, ea = float(e.loc[t, "close"]), float(e.loc[t, "volume"]), float(e.loc[t, "amount"])
            raw = float(cl.loc[t] / fa.loc[t])
            vs = float(vo.loc[t])
            cv = float(cl.loc[t] * vs)
            print(f"  {c:10s} {d} {er:9.3f} {raw:13.4f} {raw/er:8.5f} | "
                  f"{ev:13.0f} {vs:12.0f} {vs/ev:8.5f} | {ea:14.0f} {cv:12.0f} {cv*100:12.0f}")
            recs.append({"code": c, "date": d, "ext_raw_close": er, "bin_raw_close": raw,
                         "price_ratio": raw / er, "ext_volume_shares": ev, "bin_volume": vs,
                         "volume_ratio": vs / ev, "ext_amount_cny": ea,
                         "bin_close_x_volume": cv, "bin_cv_x100": cv * 100,
                         "amount_ratio_cv100_over_ext": (cv * 100) / ea})
    df = pd.DataFrame(recs)
    if len(df):
        print()
        print(f"  price  close/factor vs external raw close : "
              f"median ratio = {df.price_ratio.median():.6f}  (1.0 == exact)")
        print(f"  volume bin_volume   vs external shares    : "
              f"median ratio = {df.volume_ratio.median():.6e}   (1/factor would be ~1-3)")
        print(f"  turnover (close*volume*100) vs external   : "
              f"median ratio = {df.amount_ratio_cv100_over_ext.median():.6f}  (1.0 == exact)")
        print()
        print("  INTERPRETATION KEYS")
        print("   * price_ratio ~ 1.0  =>  close/factor is the true unadjusted price  [OK]")
        print("   * volume_ratio ~ 1    =>  volume is stored in SHARES (legacy qlib convention)")
        print("   * volume_ratio ~ 1/factor =>  volume stored as raw_shares/factor")
        print("   * volume_ratio ~ 1/(100*f) =>  volume stored in LOTS divided by factor")
        print("   * turnover ratio ~ 1  =>  close*volume IS real CNY turnover  [legacy claim]")
        print("   * turnover ratio ~ 100 =>  close*volume is real CNY turnover / 100")
    df.to_csv(OUT / "external_verify.csv", index=False)
    print("\nwrote external_verify.csv")


if __name__ == "__main__":
    main()

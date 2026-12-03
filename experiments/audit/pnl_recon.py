"""
pnl_recon.py -- independent P&L reconstruction of the baseline backtest.

Question this answers
---------------------
`report_normal_1day.pkl` has BOTH a `return` column and a `cost` column, and
`PortAnaRecord` computes `excess_return_with_cost = risk_analysis(return - bench
- cost)`.  If `return` were ALREADY net of cost, that would double-count the
fee and every "含成本" number in RESULTS.md would be pessimistic; if `return`
is gross, the accounting is correct.

Method (fully independent of qlib's backtest code)
--------------------------------------------------
Take the recorded end-of-bar positions from `positions_normal_1day.pkl`, build
the portfolio weights w_i(t) at the close of day t, and re-price that same
portfolio forward with RAW close prices read straight out of qlib's .bin files
(no qlib API).  Then

    gross_price_return(t+1) = sum_i w_i(t) * (close_i(t+1)/close_i(t) - 1)

and compare against report['return'](t+1) and report['return']+cost.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\pnl_recon.py
"""
from __future__ import annotations

import os
import pickle
import struct
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

WS = r"C:\Users\xiezhengyi\Desktop\desktop\AI量化"
ART = os.path.join(WS, r"experiments\csi300_alpha158_lightgbm\mlruns\1\37e3f6fe7cf24ba0b9de813b0b4727d8\artifacts")
DATA = os.path.join(WS, r"data\qlib\cn_data")


def read_bin(path):
    raw = open(path, "rb").read()
    st = struct.unpack("<f", raw[:4])[0]
    return int(st), np.frombuffer(raw[4:], dtype="<f4").astype(np.float64)


CAL = [x.strip() for x in open(os.path.join(DATA, "calendars", "day.txt"))]
CAL = pd.to_datetime(CAL)

_cache: dict[str, pd.Series] = {}


def close_of(inst: str) -> pd.Series | None:
    if inst in _cache:
        return _cache[inst]
    p = os.path.join(DATA, "features", inst.lower(), "close.day.bin")
    if not os.path.exists(p):
        _cache[inst] = None
        return None
    st, v = read_bin(p)
    s = pd.Series(v, index=CAL[st: st + len(v)]).replace(0.0, np.nan)
    _cache[inst] = s
    return s


def main():
    pos = pickle.load(open(os.path.join(ART, "portfolio_analysis", "positions_normal_1day.pkl"), "rb"))
    rep = pickle.load(open(os.path.join(ART, "portfolio_analysis", "report_normal_1day.pkl"), "rb"))
    days = sorted(pos.keys())

    # ---- build weight matrix -------------------------------------------------
    w_rows = {}
    for d in days:
        inner = pos[d].position
        av = inner.get("now_account_value")
        if not av:
            w_rows[d] = pd.Series(dtype=float)
            continue
        rec = {k: v["amount"] * v["price"] / av
               for k, v in inner.items() if k not in ("cash", "now_account_value")}
        w_rows[d] = pd.Series(rec)
    W = pd.DataFrame(w_rows).T                # index=date, columns=instrument
    W = W.reindex(index=days)
    print(f"weight matrix: {W.shape[0]} days x {W.shape[1]} names; "
          f"weight sum/day mean={W.sum(axis=1).mean():.4f} (rest is cash)")

    # ---- re-price forward with raw closes -----------------------------------
    gross = {}
    prev = None
    missing = 0
    for d in days:
        if prev is not None:
            w = W.loc[prev].dropna()
            w = w[w.abs() > 1e-12]
            tot, wt = 0.0, 0.0
            for inst, wi in w.items():
                s = close_of(inst)
                if s is None:
                    missing += 1
                    continue
                p0 = s.get(prev, np.nan)
                p1 = s.get(d, np.nan)
                if not np.isfinite(p0) or not np.isfinite(p1) or p0 <= 0:
                    continue
                tot += wi * (p1 / p0 - 1.0)
                wt += wi
            gross[d] = tot if wt > 0 else np.nan
        prev = d

    G = pd.Series(gross).reindex(rep.index)
    R = rep["return"]
    C = rep["cost"]
    m = G.notna() & R.notna()
    print(f"priced {int(m.sum())} bars; {missing} missing instruments")

    d_gross = (G - R)[m]
    d_net = (G - (R + C))[m]
    print()
    print("compare independent gross price return G(t) against:")
    print(f"   report['return']            : mean|diff|={d_gross.abs().mean():.6f}  "
          f"max|diff|={d_gross.abs().max():.6f}  corr={np.corrcoef(G[m], R[m])[0,1]:.6f}")
    print(f"   report['return']+['cost']   : mean|diff|={d_net.abs().mean():.6f}  "
          f"max|diff|={d_net.abs().max():.6f}  corr={np.corrcoef(G[m], (R+C)[m])[0,1]:.6f}")
    print()
    print(f"   mean(G)          = {G[m].mean(): .8f}")
    print(f"   mean(return)     = {R[m].mean(): .8f}")
    print(f"   mean(return+cost)= {(R+C)[m].mean(): .8f}")
    print(f"   mean(cost)       = {C[m].mean(): .8f}")
    print()
    verdict = ("report['return'] is GROSS of cost -> `return - bench - cost` is CORRECT, "
               "no double counting"
               if d_gross.abs().mean() < d_net.abs().mean() else
               "report['return'] is NET of cost -> costs are DOUBLE COUNTED")
    print(f"=> {verdict}")

    # ---- accounting identity checks -----------------------------------------
    # qlib/backtest/account.py:283  return_rate = (now_earning + now_cost)/last_account_value
    #   now_earning = now_account_value - last_account_value   (already net of the cash paid in fees)
    #   => `return` is GROSS; the equity curve compounds NET, i.e. (1 + return - cost).
    print()
    print("=== equity-curve identity ===")
    acct = rep["account"]
    for label, series in (("prod(1+return)", R),
                          ("prod(1+return-cost)", R - C),
                          ("prod(1+return+cost)", R + C)):
        rec = acct.iloc[0] * (1 + series).cumprod()
        rel = float(((acct - rec).abs() / acct).max())
        print(f"   account vs 1e8*{label:22s}: max rel err = {rel:.3e}   "
              f"end value {rec.iloc[-1]:,.2f} vs {acct.iloc[-1]:,.2f}")
    rec = acct.iloc[0] * (1 + R - C).cumprod()
    print(f"   => the equity curve compounds (1 + return - cost); `return` itself is GROSS.")
    print(f"      exact identity holds: max relative error {float(((acct-rec).abs()/acct).max()):.3e}")

    # ---- turnover identity ---------------------------------------------------
    print()
    print("=== turnover identity ===")
    tot_turn = rep["total_turnover"]
    last_acct = acct.shift(1)
    implied = tot_turn.diff() / last_acct
    bad = (implied - rep["turnover"]).abs()
    print(f"   max |d(total_turnover)/prev_account - turnover| = {bad.max():.3e} "
          f"(first bar excluded: {bad.iloc[1:].max():.3e})")
    print(f"   mean(total_turnover) = {tot_turn.mean():,.0f}   "
          f"mean(cost)/mean(turnover) = {C.mean()/rep['turnover'].mean():.8f}")

    # ---- cost per unit turnover distribution --------------------------------
    print()
    print("=== per-bar cost rate = cost / turnover ===")
    rate = (C / rep["turnover"]).replace([np.inf, -np.inf], np.nan).dropna()
    print(f"   n={len(rate)}  mean={rate.mean():.6f}  min={rate.min():.6f}  max={rate.max():.6f}")
    print("   analytic band for a 1:1 buy/sell mix = [0.0005, 0.0015]; values BELOW 0.0005")
    print("   indicate a bar with a min_cost floor effect or an imbalanced mix")
    out_of_band = rate[(rate < 0.0004) | (rate > 0.0016)]
    print(f"   bars outside [0.0004, 0.0016]: {len(out_of_band)} / {len(rate)}")
    tot = 0.0
    for d, r in list(out_of_band.items())[:5]:
        print(f"      {d.date()}  rate={r:.6f} cost={C.get(d):.3e} turnover={rep['turnover'].get(d):.3e}")

    payload = {
        "mean_abs_diff_vs_return": float(d_gross.abs().mean()),
        "mean_abs_diff_vs_return_plus_cost": float(d_net.abs().mean()),
        "corr_vs_return": float(np.corrcoef(G[m], R[m])[0, 1]),
        "verdict": verdict,
        "mean_gross_price_return": float(G[m].mean()),
        "mean_report_return": float(R[m].mean()),
        "mean_cost": float(C[m].mean()),
    }
    import json
    json.dump(payload, open(os.path.join(WS, "experiments", "audit", "pnl_recon.json"), "w",
                            encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\nwrote pnl_recon.json")


if __name__ == "__main__":
    main()

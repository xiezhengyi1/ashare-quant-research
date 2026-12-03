"""
v2_baseline_forensics.py -- why does alpha-lab's v2 baseline show POSITIVE IC but
-23.5%/yr, -94.7% drawdown and 34% volatility on a 50-name liquid universe?

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\v2_baseline_forensics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
D = WS / "experiments" / "alpha_lab" / "v2_base_alpha158_lgbm"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def main():
    rep = pd.read_parquet(D / "report.parquet")
    nav = pd.read_parquet(D / "nav.parquet")
    pred = pd.read_parquet(D / "pred.parquet")
    say("=" * 112)
    say("v2 BASELINE FORENSICS")
    say("=" * 112)
    say(f"    report: {rep.shape}  cols={list(rep.columns)}")
    say(f"    nav   : {nav.shape}  cols={list(nav.columns)}")
    say(f"    pred  : {pred.shape}  cols={list(pred.columns)}  index={pred.index.names}")
    say("")
    say(rep.head(3).to_string())
    say("")

    for c in rep.columns:
        if "cost" in c.lower() or "turnover" in c.lower():
            say(f"    {c}: sum={rep[c].sum():.4f}  mean={rep[c].mean():.6f}  max={rep[c].max():.4f}")

    col = "return" if "return" in rep.columns else rep.columns[0]
    r = rep[col].dropna()
    say("")
    say(f"    daily return series `{col}`: n={len(r)}  mean={r.mean():.6f}  "
        f"std={r.std(ddof=1):.6f}  min={r.min():.4f}  max={r.max():.4f}")
    say(f"    ann vol (x sqrt(243.6)) = {r.std(ddof=1)*np.sqrt(243.6):.4f}")
    say(f"    skew={r.skew():.3f}  kurt={r.kurtosis():.2f}")
    say("")
    say("    worst 12 days:")
    worst = r.nsmallest(12)
    for d, v in worst.items():
        extra = ""
        for c in rep.columns:
            if c != col and ("cost" in c.lower()):
                extra = f"  {c}={rep[c].get(d, np.nan):.5f}"
        say(f"      {str(pd.Timestamp(d).date())}  ret={v:+.4f}{extra}")
    say("")
    say(f"    sum of the 12 worst days      = {worst.sum():+.4f}")
    say(f"    sum of ALL days               = {r.sum():+.4f}")
    say(f"    sum of the 12 worst as a share= {worst.sum()/r.sum() if r.sum() else float('nan'):.3f}")
    say(f"    sum of the 1% worst ({int(len(r)*0.01)} days) = {r.nsmallest(int(len(r)*0.01)).sum():+.4f}")
    say("")
    cum = (1 + r).cumprod()
    dd = cum / cum.cummax() - 1
    say(f"    compounded NAV ratio end/start = {cum.iloc[-1]:.6f}")
    say(f"    real max drawdown              = {dd.min():.4f} on {str(dd.idxmin().date())}")
    say(f"    peak before the trough         = {str(cum.loc[:dd.idxmin()].idxmax().date())}")
    say("")

    # is the drawdown concentrated?
    trough = dd.idxmin()
    pre = cum.loc[:trough]
    peak_date = pre.idxmax()
    seg = r.loc[peak_date:trough]
    say(f"    drawdown segment {str(pd.Timestamp(peak_date).date())} -> {str(pd.Timestamp(trough).date())}:")
    say(f"      n={len(seg)}  sum={seg.sum():+.4f}  min={seg.min():+.4f}  mean={seg.mean():+.6f}")
    say(f"      worst day in segment: {str(seg.idxmin().date())} {seg.min():+.4f}")

    # signal / portfolio consistency
    say("")
    say("    --- signal vs realized portfolio ---")
    if isinstance(pred.index, pd.MultiIndex) and pred.shape[1] >= 1:
        p = pred[pred.columns[0]]
        say(f"    pred: {p.index.get_level_values(0).nunique()} dates  "
            f"{p.index.get_level_values(1).nunique()} instruments  n={len(p)}")
        say(f"    pred date range: {p.index.get_level_values(0).min().date()} .. "
            f"{p.index.get_level_values(0).max().date()}")
        say(f"    report date range: {pd.Timestamp(r.index.min()).date()} .. "
            f"{pd.Timestamp(r.index.max()).date()}")
    say("")
    say("    INTERPRETATION")
    say("    A positive IC (0.0326, NW t=9.4) with strongly negative long-only returns")
    say("    means the cross-sectional ordering carries information but the LONG leg")
    say("    does not earn it.  Candidate mechanisms, in the order I would test them:")
    say("      1. the label is already realised at the feature timestamp (e.g. an")
    say("         open-to-close label at t is computable from day-t features) -> the IC")
    say("         is measured against something untradeable and says nothing about P&L")
    say("      2. short-leg-driven IC: check the bottom-50 bucket return")
    say("      3. cost/turnover: cumulative cost ratio is ~0.52 of NAV")
    say("      4. universe: verify univ_liquid300 is genuinely point-in-time and not")
    say("         biased toward names that subsequently collapsed")
    say("      5. delist write-down at 0% recovery firing on live names")

    (WS / "experiments" / "audit" / "v2_baseline_forensics_console.txt").write_text(
        "\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote v2_baseline_forensics_console.txt")


if __name__ == "__main__":
    main()

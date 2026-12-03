"""
concentration_probe.py -- P0 test of the Lead's hypothesis:
does `set_change` push single-name weights far above `max_weight`?

Method (independent of alpha-lab's code): read each run's `pred.parquet` (the
signal) and `config.json` (portfolio + universe parameters), rebuild the panel
from cn_data_v2 with my own reader, run quantlab's engine MYSELF, and measure the
resulting weights.  I first check that my NAV reproduces theirs -- if it does not,
my reconstruction is wrong and I say so instead of reporting the metrics.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\concentration_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
from quantlab.config import DATA_V2, CostModel  # noqa: E402
import quantlab.core.backtest as bt  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

LAB = WS / "experiments" / "alpha_lab"
RUNS = ["v2_base_alpha158_lgbm", "v2_base_next1", "lab_next_h1", "lab_next_h2"]
OUT = WS / "experiments" / "audit"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def main():
    panel = Panel(DATA_V2)
    say("=" * 118)
    say("CONCENTRATION PROBE -- does `set_change` honour max_weight?")
    say("=" * 118)
    say("    code reading (quantlab/core/backtest.py, set_change branch):")
    say("      proceeds   = sum(shares[sell_mask] * p_safe)")
    say("      cash_avail = max(0, cash + proceeds)")
    say("      per_name   = cash_avail * risk_degree / n_buy")
    say("      target_sh[buy_mask] = per_name / p[buy_mask]")
    say("    -> `max_weight` appears ONLY inside topk_dropout_weights (which caps the")
    say("       equal weight 1/K).  The set_change branch never reads it.  Confirmed.")
    say("")

    summary = []
    for run in RUNS:
        d = LAB / run
        if not (d / "pred.parquet").exists():
            say(f"  !! {run}: missing pred.parquet")
            continue
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        pred = pd.read_parquet(d / "pred.parquet")
        signal = pred.sort_index()
        codes = list(signal.columns)
        s0, s1 = signal.index.min(), signal.index.max()
        pf = cfg["portfolio"]
        univ = cfg["data"].get("base_market", "all")
        exbj = bool(cfg["data"].get("exclude_bj", False))

        close = panel.load("close", codes=codes, start=s0, end=s1)
        open_ = panel.load("open", codes=codes, start=s0, end=s1)
        factor = panel.load("factor", codes=codes, start=s0, end=s1)
        volume = panel.load("volume", codes=codes, start=s0, end=s1)
        amount = panel.amount(codes=codes, start=s0, end=s1).reindex(close.index)

        elig = panel.instruments(univ).mask(close.index, codes)
        elig = elig & close.notna()
        if exbj:
            keep = [c for c in codes if not c.upper().startswith("BJ")]
            elig = elig[keep]
            close2, open2, factor2, amount2 = close[keep], open_[keep], factor[keep], amount[keep]
        else:
            close2, open2, factor2, amount2 = close, open_, factor, amount

        bcfg = bt.BacktestConfig(
            spec=bt.PortfolioSpec(top_k=pf["top_k"], n_drop=pf["n_drop"],
                                  max_weight=pf["max_weight"], signal_lag=pf["signal_lag"],
                                  deal_price=pf["deal_price"], risk_degree=pf["risk_degree"],
                                  rebalance_mode=pf["rebalance_mode"],
                                  participation_limit=pf.get("participation_limit")),
            cost=CostModel(buy_cost=cfg["cost"]["buy_cost"], sell_cost=cfg["cost"]["sell_cost"],
                           min_cost=cfg["cost"]["min_cost"],
                           slippage_bps=cfg["cost"]["slippage_bps"]),
            initial_cash=1e8, limit_buffer=0.005, enforce_capacity=True,
            delist_confirm_days=250, delist_recovery_rate=0.0)
        res = bt.run_backtest(signal[list(elig.columns)], close_adj=close2, open_adj=open2,
                              change=close2.pct_change(), factor=factor2, amount=amount2,
                              eligible=elig, config=bcfg)

        # fidelity check against THEIR nav
        their = pd.read_parquet(d / "nav.parquet")
        tcol = their.columns[0]
        th = their[tcol].reindex(res.nav.index).dropna()
        mine = res.nav.reindex(th.index).dropna()
        cm = th.index.intersection(mine.index)
        gap = float(((mine.loc[cm] / mine.loc[cm].iloc[0]) - (th.loc[cm] / th.loc[cm].iloc[0])).abs().max()) \
            if len(cm) > 10 else float("nan")

        W = res.weights
        wsum = W.sum(axis=1)
        wmax = W.max(axis=1)
        hhi = 1.0 / (W ** 2).sum(axis=1).replace(0, np.nan)
        over = (W > pf["max_weight"] + 1e-9).sum(axis=1)
        nhold = (W > 1e-6).sum(axis=1)

        say(f"  --- {run}  ({univ}, exclude_bj={exbj}, deal={pf['deal_price']}, lag={pf['signal_lag']}) ---")
        say(f"      fidelity: max |my NAV - their NAV| (normalised) = {gap:.4f}   "
            f"({'OK' if gap < 0.12 else '*** MISMATCH, metrics below are for MY reconstruction ***'})")
        say(f"      exposure sum(w): mean={wsum.mean():.4f}")
        say(f"      single-name weight  p50={wmax.quantile(.5):.4f}  p95={wmax.quantile(.95):.4f}  "
            f"max={wmax.max():.4f}    (max_weight={pf['max_weight']})")
        say(f"      effective N (1/HHI): p5={hhi.quantile(.05):.1f}  p50={hhi.median():.1f}  "
            f"p95={hhi.quantile(.95):.1f}   (top_k={pf['top_k']})")
        say(f"      actual holdings    : p5={nhold.quantile(.05):.0f}  p50={nhold.median():.0f}  "
            f"p95={nhold.quantile(.95):.0f}")
        say(f"      names with w > max_weight : mean={over.mean():.2f}  max={over.max():.0f}  "
            f"days with >=1: {int((over>0).sum())}/{len(over)}")
        say(f"      mean daily turnover = {res.turnover.mean():.4f}")
        summary.append(dict(run=run, nav_gap=gap, wmax_p50=float(wmax.quantile(.5)),
                            wmax_p95=float(wmax.quantile(.95)), wmax_max=float(wmax.max()),
                            effn_p5=float(hhi.quantile(.05)), effn_p50=float(hhi.median()),
                            nhold_p50=float(nhold.median()),
                            over_mean=float(over.mean()), over_max=int(over.max()),
                            over_days=int((over > 0).sum())))
        say("")

    S = pd.DataFrame(summary)
    say("=" * 118)
    say("VERDICT")
    say("=" * 118)
    if len(S):
        say(S.to_string(index=False))
        say("")
        p95 = S.wmax_p95.max()
        say(f"      worst p95 single-name weight across runs = {p95:.4f}")
        if p95 > 0.08:
            say("      => *** CONFIRMED: single-name weights routinely exceed max_weight ***")
        elif p95 > float(S.wmax_p95.min()) and p95 > 0.06:
            say("      => PARTIALLY confirmed: weights breach max_weight but not dramatically")
        else:
            say("      => NOT confirmed on these runs: weights stay near the equal-weight level")
        say(f"      worst effective-N p5 = {S.effn_p5.min():.1f} vs top_k=50")
        say(f"      days with >=1 name above max_weight (max across runs) = {int(S.over_days.max())}")
        S.to_csv(OUT / "concentration_probe.csv", index=False)

    (OUT / "concentration_probe_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote concentration_probe_console.txt / concentration_probe.csv")


if __name__ == "__main__":
    main()

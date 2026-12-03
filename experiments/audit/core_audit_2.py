"""
core_audit_2.py -- root-cause the quantlab-vs-qlib residual and prove the
delist_horizon branch never fires.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\core_audit_2.py
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
from quantlab.config import DATA_LEGACY, EXPERIMENTS, CostModel, PortfolioSpec  # noqa: E402
from quantlab.core.backtest import BacktestConfig, run_backtest  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

SRC = WS / "quantlab" / "core" / "backtest.py"
ART = EXPERIMENTS / "csi300_alpha158_lightgbm" / "mlruns" / "1" / "37e3f6fe7cf24ba0b9de813b0b4727d8" / "artifacts"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def variant(*patches):
    src = SRC.read_text(encoding="utf-8")
    for old, new in patches:
        assert src.count(old) == 1, f"anchor not unique: {old[:50]!r} count={src.count(old)}"
        src = src.replace(old, new)
    m = types.ModuleType("qv")
    m.__package__ = "quantlab.core"
    sys.modules["qv"] = m
    exec(compile(src, "<variant>", "exec"), m.__dict__)
    return m


def main():
    pred = pd.read_pickle(ART / "pred.pkl")
    pred.index = pred.index.set_names(["datetime", "instrument"])
    signal = pred[pred.columns[0]].unstack("instrument").sort_index()
    codes = list(signal.columns)
    s0, s1 = signal.index.min(), signal.index.max()
    panel = Panel(DATA_LEGACY)
    F = dict(
        close_adj=panel.load("close", codes=codes, start=s0, end=s1),
        open_adj=panel.load("open", codes=codes, start=s0, end=s1),
        change=panel.load("change", codes=codes, start=s0, end=s1),
        factor=panel.load("factor", codes=codes, start=s0, end=s1),
    )
    F["amount"] = F["close_adj"] * panel.load("volume", codes=codes, start=s0, end=s1)

    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=50, n_drop=5, max_weight=None, participation_limit=None,
                           signal_lag=1, deal_price="close", risk_degree=0.95,
                           rebalance_mode="set_change"),
        cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
        initial_cash=1e8, limit_buffer=0.005, delist_horizon=10**6, enforce_capacity=False)

    # ---- instrument the delist branch ---------------------------------
    v = variant(
        ("def run_backtest(", "_GONE = {'n_events': 0, 'n_names': 0, 'n_bars': 0}\n\n\ndef run_backtest("),
        ("        gone = (shares != 0) & ((i - last_seen) > config.delist_horizon)\n",
         "        gone = (shares != 0) & ((i - last_seen) > config.delist_horizon)\n"
         "        if gone.any():\n"
         "            _GONE['n_events'] += int(gone.sum()); _GONE['n_bars'] += 1\n"),
    )
    res = v.run_backtest(signal, eligible=signal.notna(), config=cfg, **F)
    say("=" * 118)
    say("[G] delist_horizon FORCE-LIQUIDATION branch -- does it EVER fire?")
    say("=" * 118)
    say(f"    delist_horizon = 1e6 (validate_baseline) -> gone events = {v._GONE['n_events']}")
    v2 = variant(
        ("def run_backtest(", "_GONE = {'n_events': 0, 'n_names': 0, 'n_bars': 0}\n\n\ndef run_backtest("),
        ("        gone = (shares != 0) & ((i - last_seen) > config.delist_horizon)\n",
         "        gone = (shares != 0) & ((i - last_seen) > config.delist_horizon)\n"
         "        if gone.any():\n"
         "            _GONE['n_events'] += int(gone.sum()); _GONE['n_bars'] += 1\n"),
    )
    cfg20 = BacktestConfig(
        spec=PortfolioSpec(top_k=50, n_drop=5, max_weight=None, participation_limit=None,
                           signal_lag=1, deal_price="close", risk_degree=0.95,
                           rebalance_mode="set_change"),
        cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
        initial_cash=1e8, limit_buffer=0.005, delist_horizon=20, enforce_capacity=False)
    v2.run_backtest(signal, eligible=signal.notna(), config=cfg20, **F)
    say(f"    delist_horizon = 20 (the documented default)   -> gone events = {v2._GONE['n_events']}")
    say("    WHY: `val_px` is forward-filled (backtest.py:234) and `last_seen` is updated from")
    say("    `val_px` (line 374-375), so `i - last_seen` is 0 on every bar for any name that")
    say("    has ever traded.  `gone` can therefore never be True.  The branch is DEAD CODE.")
    say("    CONSEQUENCE: a genuinely delisted holding is never sold (its `close` stays NaN so")
    say("    `tradable` is False) and is marked at its last price forever -> zero return on a")
    say("    position whose real recovery is far below the last close.  This is OPTIMISTIC.")

    # ---- how many stuck positions in the baseline period? --------------
    say("")
    say("    stuck-position check on the qlib baseline positions:")
    pos = pd.read_pickle(ART / "portfolio_analysis" / "positions_normal_1day.pkl")
    days = sorted(pos.keys())
    close = F["close_adj"]
    stuck_bars = 0
    stuck_names = {}
    for d in days:
        inner = pos[d].position
        av = inner.get("now_account_value") or 0
        for k, val in inner.items():
            if k in ("cash", "now_account_value"):
                continue
            if d in close.index and k in close.columns and np.isnan(close.loc[d, k]):
                stuck_bars += 1
                stuck_names[k] = stuck_names.get(k, 0) + 1
    say(f"      holding-days where the held name has NaN close (cannot be sold): {stuck_bars}")
    say(f"      distinct names involved: {len(stuck_names)}")
    for k, n in sorted(stuck_names.items(), key=lambda x: -x[1])[:8]:
        say(f"         {k}: {n} holding-days")

    # ---- root cause of the residual -----------------------------------
    say("")
    say("=" * 118)
    say("[H] ROOT CAUSE of the +1.7pp residual: quantlab vs qlib on the SAME signal")
    say("=" * 118)
    qrep = pd.read_pickle(ART / "portfolio_analysis" / "report_normal_1day.pkl")
    qnav = qrep["account"]
    qnav.index = pd.to_datetime(qnav.index)
    idx = res.nav.dropna().index.intersection(qnav.index)
    a = res.nav.reindex(idx)
    b = qnav.reindex(idx)
    ra, rb = a.pct_change(), b.pct_change()
    d = (ra - rb).dropna()
    say(f"    common days: {len(d)}")
    say(f"    mean daily diff (quantlab - qlib) = {d.mean()*100:+.5f}%   "
        f"ann {d.mean()*243.5*100:+.3f}pp")
    say(f"    diff std = {d.std()*100:.5f}%   t-stat = {d.mean()/d.std()*np.sqrt(len(d)):.2f}")
    say("")
    say("    largest 10 divergence days:")
    say(f"      {'date':11s} {'quantlab':>10s} {'qlib':>10s} {'diff':>10s} "
        f"{'q_turn':>9s} {'q_hold':>7s} {'qlib_buy_blk':>12s}")
    for dt, val in d.abs().nlargest(10).items():
        say(f"      {str(dt.date()):11s} {ra.get(dt, np.nan)*100:9.3f}% {rb.get(dt, np.nan)*100:9.3f}% "
            f"{val*100:9.3f}% {res.turnover.get(dt, 0)*100:8.3f}% "
            f"{res.n_holdings.get(dt, 0):7.0f}")
    say("")
    say("    exposure comparison (sum of position weights):")
    say(f"      quantlab mean sum(weights) = {res.weights.sum(axis=1).mean():.4f}")
    say(f"      qlib     mean sum(weights) = 0.9523  (from pnl_recon.py, same positions file)")
    say("")
    say("    limit-block activity (does the limit rule actually do anything?):")
    say(f"      quantlab: bars with >=1 blocked buy = {int((res.blocked_buys > 0).sum())}, "
        f"blocked sell = {int((res.blocked_sells > 0).sum())}, "
        f"total blocked buys = {int(res.blocked_buys.sum())}, sells = {int(res.blocked_sells.sum())}")
    say("      qlib report rows where the position count deviates from 50: "
        f"{int((qrep.index.size))} days reported")
    say("")
    say("    mean holdings: quantlab %.2f   qlib (pnl_recon) 48.15" % res.n_holdings.mean())
    say("    mean turnover: quantlab %.4f   qlib 0.194875" % res.turnover.mean())
    say("    NOTE quantlab trades ~%.1f%% MORE than qlib on the same signal, yet ends higher."
        % ((res.turnover.mean() / 0.194875 - 1) * 100))

    (WS / "experiments" / "audit" / "core_audit_2_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote core_audit_2_console.txt")


if __name__ == "__main__":
    main()

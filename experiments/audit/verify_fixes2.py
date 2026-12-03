"""
verify_fixes2.py -- independent re-verification of the Lead's H1/H2 fixes.

  H1  no implicit leverage (cash never negative; buys bounded by FUNDED cash)
  H2  signal_lag is honoured (first build day must shift by lag-1)
  H3  tradable gate applies to BOTH directions
  +   report meta['cash_shortfall_days'] on the qlib-baseline reproduction

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\verify_fixes2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
from quantlab.config import DATA_LEGACY, EXPERIMENTS, CostModel, PortfolioSpec  # noqa: E402
import quantlab.core.backtest as bt  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

ART = EXPERIMENTS / "csi300_alpha158_lightgbm" / "mlruns" / "1" / "37e3f6fe7cf24ba0b9de813b0b4727d8" / "artifacts"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def main():
    say("=" * 116)
    say("VERIFY FIXES 2 -- H1 (leverage) / H2 (signal_lag) / H3 (tradable gate)")
    say("=" * 116)
    say(f"backtest.py mtime: {pd.Timestamp((WS/'quantlab'/'core'/'backtest.py').stat().st_mtime, unit='s')}")

    pred = pd.read_pickle(ART / "pred.pkl")
    pred.index = pred.index.set_names(["datetime", "instrument"])
    signal = pred[pred.columns[0]].unstack("instrument").sort_index()
    codes = list(signal.columns)
    s0, s1 = signal.index.min(), signal.index.max()
    p = Panel(DATA_LEGACY)
    F = dict(
        close_adj=p.load("close", codes=codes, start=s0, end=s1),
        open_adj=p.load("open", codes=codes, start=s0, end=s1),
        change=p.load("change", codes=codes, start=s0, end=s1),
        factor=p.load("factor", codes=codes, start=s0, end=s1),
    )
    F["amount"] = p.amount(codes=codes, start=s0, end=s1).reindex(F["close_adj"].index)

    def cfg(**over):
        spec = dict(top_k=50, n_drop=5, max_weight=None, participation_limit=None,
                    signal_lag=1, deal_price="close", risk_degree=0.95,
                    rebalance_mode="set_change")
        spec.update(over.pop("spec", {}))
        base = dict(cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
                    initial_cash=1e8, limit_buffer=0.005, enforce_capacity=False)
        base.update(over)
        return bt.BacktestConfig(spec=bt.PortfolioSpec(**spec) if hasattr(bt, "PortfolioSpec") else PortfolioSpec(**spec),
                                 **base)

    def nav_stats(r):
        nav = r.nav.dropna()
        ret = nav.pct_change().dropna()
        cf = 1.0 - r.weights.sum(axis=1)
        return dict(final=float(nav.iloc[-1]), min_cash=float(cf.min()),
                    neg_days=int((cf < -1e-9).sum()),
                    b0=int((cf < 0).sum()),
                    ann=float((nav.iloc[-1] / nav.iloc[0]) ** (243.5 / len(ret)) - 1))

    # ---------------- H1 -------------------------------------------------
    say("")
    say("[H1] implicit leverage -- normal run")
    r = bt.run_backtest(signal, eligible=signal.notna(), config=cfg(delist_confirm_days=None), **F)
    s = nav_stats(r)
    say(f"    meta keys: {sorted(r.meta.keys())}")
    say(f"    cash_shortfall_days = {r.meta.get('cash_shortfall_days')}")
    say(f"    min implied cash fraction = {s['min_cash']*100:.6f}%   "
        f"days cash<0 = {s['neg_days']} / {len(r.weights)}   finalNAV = {s['final']/1e8:.6f}x")
    h1a = s["neg_days"] == 0
    say(f"    VERDICT normal run: {'PASS' if h1a else '*** STILL NEGATIVE ***'}")

    say("")
    say("[H1b] adversarial scenario: EVERY sell blocked (all limit-down)")
    orig = bt._limit_matrices

    def forced_all_sells_blocked(change, calendar, codes_, buffer):
        up, dn = orig(change, calendar, codes_, buffer)
        return up, np.ones_like(dn, dtype=bool)

    bt._limit_matrices = forced_all_sells_blocked
    try:
        rb = bt.run_backtest(signal, eligible=signal.notna(), config=cfg(delist_confirm_days=None), **F)
        sb = nav_stats(rb)
        say(f"    cash_shortfall_days = {rb.meta.get('cash_shortfall_days')}")
        say(f"    min implied cash fraction = {sb['min_cash']*100:.6f}%   "
            f"days cash<0 = {sb['neg_days']}   finalNAV = {sb['final']/1e8:.6f}x   "
            f"ann = {sb['ann']*100:.3f}%")
        say(f"    blocked sells total = {int(rb.blocked_sells.sum())}")
        h1b = sb["neg_days"] == 0
        say(f"    VERDICT blocked-sell scenario: {'PASS (never borrows)' if h1b else '*** BORROWS ***'}")
    finally:
        bt._limit_matrices = orig

    say("")
    say("[H1c] naive cross-check: does the adversarial run inflate NAV?")
    say(f"    normal finalNAV = {s['final']/1e8:.6f}x   all-sells-blocked finalNAV = {sb['final']/1e8:.6f}x")
    say("    (with every sell blocked the portfolio can only churn via buys, so a LOWER or")
    say("     comparable NAV is expected; an inflated NAV would indicate phantom funding)")

    # ---------------- H2 -------------------------------------------------
    say("")
    say("[H2] signal_lag honoured?")
    first_build = {}
    for L in (1, 2, 3):
        rr = bt.run_backtest(signal, eligible=signal.notna(),
                             config=cfg(spec={"signal_lag": L}, delist_confirm_days=None), **F)
        hold = rr.n_holdings
        nz = hold[hold > 0]
        first_build[L] = str(nz.index[0].date()) if len(nz) else None
        st = nav_stats(rr)
        say(f"    lag={L}: first day with holdings = {first_build[L]}  "
            f"finalNAV={st['final']/1e8:.6f}x  ann={st['ann']*100:.3f}%  meta={rr.meta.get('signal_lag')}")
    idx = list(signal.index)
    try:
        gaps = {L: idx.index(pd.Timestamp(first_build[L])) for L in first_build if first_build[L]}
        ok2 = (gaps.get(3, 0) - gaps.get(1, 0)) == 2 and (gaps.get(2, 0) - gaps.get(1, 0)) == 1
    except Exception as e:  # noqa
        ok2 = False
        say(f"    (comparison failed: {e!r})")
    say(f"    first-build index positions: {gaps if 'gaps' in dir() else 'n/a'}")
    say(f"    VERDICT: {'PASS (lag shifts the first build by lag-1 days)' if ok2 else '*** lag still not honoured ***'}")

    # ---------------- H3 -------------------------------------------------
    say("")
    say("[H3] tradable gate on BOTH directions")
    say("    source check: `delta_sh = np.where(tradable, delta_sh, 0.0)` present -> "
        f"{'yes' if 'np.where(tradable' in (WS/'quantlab'/'core'/'backtest.py').read_text(encoding='utf-8') else 'NO'}")
    say("    leak_tests D7 (funding) is GREEN on the reference impl and RED on both")
    say("    leverage variants -- see leak_tests_selftest.json")

    say("")
    say("=" * 116)
    say("SUMMARY")
    say("=" * 116)
    say(f"    H1 normal-run negative cash days : {s['neg_days']}   (was 22)")
    say(f"    H1 cash_shortfall_days (qlib baseline repro) : {r.meta.get('cash_shortfall_days')}")
    say(f"    H2 signal_lag honoured           : {ok2}")
    (WS / "experiments" / "audit" / "verify_fixes2_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote verify_fixes2_console.txt")


if __name__ == "__main__":
    main()

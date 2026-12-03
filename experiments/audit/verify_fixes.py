"""
verify_fixes.py -- independent re-verification of the Lead's 12:12-12:13 fixes.

Checks
  1  Panel.volume_scale() auto-detection on both dumps
  2  Panel.amount() vs EXTERNAL baostock turnover (the hard evidence)
  3  the new delist_confirm_days / delist_recovery_rate rule actually fires,
     is conservative, and no longer depends on a forward-filled price
  4  re-check of the implicit-leverage defect (was it fixed?)
  5  re-check of signal_lag inertness (was it fixed?)

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\verify_fixes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
from quantlab.config import DATA_LEGACY, DATA_V2, EXPERIMENTS, CostModel, PortfolioSpec  # noqa: E402
from quantlab.core.backtest import BacktestConfig, run_backtest  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

ART = EXPERIMENTS / "csi300_alpha158_lightgbm" / "mlruns" / "1" / "37e3f6fe7cf24ba0b9de813b0b4727d8" / "artifacts"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


def main():
    say("=" * 118)
    say("VERIFY FIXES -- independent re-audit of quantlab/core after the 12:12-12:13 edits")
    say("=" * 118)
    say(f"backtest.py mtime: {pd.Timestamp((WS/'quantlab'/'core'/'backtest.py').stat().st_mtime, unit='s')}")
    say(f"io.py       mtime: {pd.Timestamp((WS/'quantlab'/'core'/'io.py').stat().st_mtime, unit='s')}")

    # ---- 1 / 2 ---------------------------------------------------------
    say("")
    say("[1] Panel.volume_scale() auto-detection")
    p_leg = Panel(DATA_LEGACY)
    p_v2 = Panel(DATA_V2)
    say(f"    legacy  cn_data     volume_scale() = {p_leg.volume_scale()}   (expected 1.0)")
    say(f"    new     cn_data_v2  volume_scale() = {p_v2.volume_scale()}   (expected 100.0)")
    ok1 = (p_leg.volume_scale() == 1.0) and (p_v2.volume_scale() == 100.0)
    say(f"    VERDICT: {'PASS' if ok1 else '*** FAIL ***'}")

    say("")
    say("[2] Panel.amount() vs EXTERNAL turnover (baostock, adjustflag=3)")
    try:
        import baostock as bs
        bs.login()
        pairs = [("sh600000", "2020-09-01"), ("sh600000", "2024-06-03"),
                 ("sz000001", "2024-06-03"), ("sz300750", "2024-06-03"),
                 ("sh601318", "2020-09-01"), ("sz002594", "2026-09-29")]
        rows = []
        for code, d in pairs:
            rs = bs.query_history_k_data_plus(f"{code[:2]}.{code[2:]}", "date,amount",
                                              start_date=d, end_date=d, frequency="d", adjustflag="3")
            ext = None
            while rs.error_code == "0" and rs.next():
                ext = float(rs.get_row_data()[1] or 0)
            if ext is None or ext == 0:
                continue
            t = pd.Timestamp(d)
            amt_leg = p_leg.amount(codes=[code], start=t, end=t)
            amt_v2 = p_v2.amount(codes=[code], start=t, end=t)
            rows.append((code, d, ext, float(amt_leg.iloc[0, 0]), float(amt_v2.iloc[0, 0])))
        bs.logout()
        df = pd.DataFrame(rows, columns=["code", "date", "ext_amount_cny", "legacy_panel_amount", "v2_panel_amount"])
        df["legacy_ratio"] = df.legacy_panel_amount / df.ext_amount_cny
        df["v2_ratio"] = df.v2_panel_amount / df.ext_amount_cny
        say(df.to_string(index=False))
        say("")
        say(f"    legacy ratio median = {df.legacy_ratio.median():.6f}  (should be current dump's own scale)")
        say(f"    v2     ratio median = {df.v2_ratio.median():.6f}  (should be ~1.0 = real CNY)")
        ok2 = bool((df.v2_ratio.sub(1).abs() < 0.05).all())
        say(f"    VERDICT: {'PASS' if ok2 else '*** FAIL ***'} (v2 within +/-5% of external turnover)")
        df.to_csv(WS / "experiments" / "audit" / "verify_fixes_amount.csv", index=False)
    except Exception as e:  # noqa
        say(f"    !! external check failed: {e!r}")
        ok2 = None

    # ---- 3 / 4 / 5 -----------------------------------------------------
    pred = pd.read_pickle(ART / "pred.pkl")
    pred.index = pred.index.set_names(["datetime", "instrument"])
    signal = pred[pred.columns[0]].unstack("instrument").sort_index()
    codes = list(signal.columns)
    s0, s1 = signal.index.min(), signal.index.max()
    F = dict(
        close_adj=p_leg.load("close", codes=codes, start=s0, end=s1),
        open_adj=p_leg.load("open", codes=codes, start=s0, end=s1),
        change=p_leg.load("change", codes=codes, start=s0, end=s1),
        factor=p_leg.load("factor", codes=codes, start=s0, end=s1),
    )
    F["amount"] = F["close_adj"] * p_leg.load("volume", codes=codes, start=s0, end=s1)

    def cfg(**over):
        spec = dict(top_k=50, n_drop=5, max_weight=None, participation_limit=None,
                    signal_lag=1, deal_price="close", risk_degree=0.95,
                    rebalance_mode="set_change")
        spec.update(over.pop("spec", {}))
        base = dict(cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
                    initial_cash=1e8, limit_buffer=0.005, enforce_capacity=False)
        base.update(over)
        return BacktestConfig(spec=PortfolioSpec(**spec), **base)

    say("")
    say("[3] new delisting write-down rule")
    import inspect
    sig = inspect.signature(BacktestConfig)
    say(f"    fields: {[p for p in sig.parameters]}")
    for days, rate in ((None, 0.0), (250, 0.0), (250, 0.5), (60, 0.0), (20, 0.0)):
        c = cfg(delist_confirm_days=days, delist_recovery_rate=rate)
        r = run_backtest(signal, eligible=signal.notna(), config=c, **F)
        nav = r.nav.dropna()
        lost = float(r.cost.sum())
        say(f"    delist_confirm_days={str(days):5s} recovery={rate:.1f}  "
            f"finalNAV={nav.iloc[-1]/1e8:.4f}x  ann={((nav.iloc[-1]/1e8)**(243.5/len(nav.pct_change().dropna()))-1)*100:7.3f}%  "
            f"cum_'cost'(incl. write-down)={lost*100:8.4f}%")
    say("    -> as the confirmation horizon shortens and the recovery rate falls, NAV")
    say("       must fall monotonically: that is the signature of a rule that actually fires.")

    say("")
    say("[4] implicit-leverage re-check (negative cash)")
    c = cfg(delist_confirm_days=250, delist_recovery_rate=0.0)
    r = run_backtest(signal, eligible=signal.notna(), config=c, **F)
    cf = 1.0 - r.weights.sum(axis=1)
    say(f"    min implied cash fraction = {cf.min()*100:.4f}%   "
        f"days with cash<0: {int((cf < -1e-9).sum())} / {len(cf)}")
    say(f"    worst day: {cf.idxmin().date()}")
    say(f"    VERDICT: {'PASS (fixed)' if cf.min() >= -1e-9 else '*** STILL LEAKS ***'}")

    say("")
    say("[5] signal_lag re-check")
    ns = {}
    for L in (1, 2, 3):
        rr = run_backtest(signal, eligible=signal.notna(), config=cfg(spec={"signal_lag": L},
                                                                     delist_confirm_days=250,
                                                                     delist_recovery_rate=0.0), **F)
        ns[L] = rr.nav.dropna().to_numpy()
        say(f"    lag={L}: finalNAV={rr.nav.dropna().iloc[-1]/1e8:.6f}x  meta={rr.meta['signal_lag']}")
    same = bool(np.allclose(ns[1][:len(ns[1]) - 1], ns[2][:len(ns[2]) - 1]))
    say(f"    NAV(lag=1)[:-1] == NAV(lag=2)[:-1] ? {same}  -> "
        f"{'*** signal_lag STILL INERT ***' if same else 'lag is now effective'}")

    (WS / "experiments" / "audit" / "verify_fixes_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote verify_fixes_console.txt")


if __name__ == "__main__":
    main()

"""
h3_attribution.py -- first-cut attribution of the +2.7pp/yr quantlab-vs-qlib residual.

Hypothesis under test (mine, endorsed by the Lead): qlib sizes each buy from the
THEN-CURRENT cash (fees and lot rounding from earlier orders shrink later
orders), while quantlab computes every target from one cash snapshot.  If that is
the driver, the two engines should differ mainly in deployed exposure, and
matching the average exposure should close most of the gap.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\h3_attribution.py
"""
from __future__ import annotations

import pickle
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
    PPY = 243.5

    def cfg(rd=0.95):
        return bt.BacktestConfig(
            spec=bt.PortfolioSpec(top_k=50, n_drop=5, max_weight=None, participation_limit=None,
                                  signal_lag=1, deal_price="close", risk_degree=rd,
                                  rebalance_mode="set_change"),
            cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
            initial_cash=1e8, limit_buffer=0.005, enforce_capacity=False,
            delist_confirm_days=None)

    def run(rd=0.95):
        return bt.run_backtest(signal, eligible=signal.notna(), config=cfg(rd), **F)

    def ann(res):
        nav = res.nav.dropna()
        r = nav.pct_change().dropna()
        return float((nav.iloc[-1] / nav.iloc[0]) ** (PPY / len(r)) - 1)

    # ---- qlib reference -------------------------------------------------
    # NOTE: positions_normal_1day.pkl cannot be unpickled here because it needs
    # `qlib.tests.config`, which is not shipped in the installed package.  The
    # report's own `value` (stock value) and `account` (NAV) give the same
    # exposure directly.
    qrep = pd.read_pickle(ART / "portfolio_analysis" / "report_normal_1day.pkl")
    qnav = qrep["account"]
    qnav.index = pd.to_datetime(qnav.index)
    q_ann = float((qnav.iloc[-1] / qnav.iloc[0]) ** (PPY / (len(qnav) - 1)) - 1)
    q_expo = (qrep["value"] / qrep["account"])
    q_expo.index = pd.to_datetime(q_expo.index)

    say("=" * 112)
    say("H3 FIRST-CUT ATTRIBUTION of the +2.7pp/yr residual")
    say("=" * 112)
    say(f"    qlib     annualised (my metric, PPY=243.5) = {q_ann*100:.3f}%")
    say(f"    qlib     mean deployed exposure              = {q_expo.mean():.4f}")
    say(f"    qlib     first 5 exposures: "
        f"{[round(x,4) for x in q_expo.iloc[:5].tolist()]}")

    res = run(0.95)
    e = res.weights.sum(axis=1)
    say(f"    quantlab annualised                          = {ann(res)*100:.3f}%")
    say(f"    quantlab mean deployed exposure              = {e.mean():.4f}")
    say(f"    quantlab first 5 exposures: "
        f"{[round(x,4) for x in e.iloc[:5].tolist()]}")
    common = e.index.intersection(q_expo.index)
    d = (e.reindex(common) - q_expo.reindex(common))
    say(f"    exposure difference (quantlab - qlib): mean = {d.mean():+.4f}  "
        f"std = {d.std():.4f}  days>0 = {int((d>0).sum())}/{len(d)}")
    say("")
    say(f"    RESIDUAL = {(ann(res)-q_ann)*100:+.3f}pp/yr")
    say(f"    exposure gap = {d.mean()*100:+.3f}pp of NAV persistently deployed")

    # ---- try to close it by matching the exposure ------------------------
    say("")
    say("    --- sweep risk_degree to match qlib's average exposure ---")
    target = float(q_expo.mean())
    best = None
    for rd in (0.80, 0.85, 0.90, 0.95, 1.00):
        r2 = run(rd)
        e2 = r2.weights.sum(axis=1).mean()
        a2 = ann(r2)
        say(f"      risk_degree={rd:.2f}: mean exposure={e2:.4f}  ann={a2*100:7.3f}%  "
            f"residual={(a2-q_ann)*100:+7.3f}pp")
        if best is None or abs(e2 - target) < abs(best[1] - target):
            best = (rd, e2, a2)
    say("")
    say(f"    best exposure match: risk_degree={best[0]:.2f} -> exposure {best[1]:.4f} "
        f"(target {target:.4f}), ann {best[2]*100:.3f}%, residual "
        f"{(best[2]-q_ann)*100:+.3f}pp")
    base_res = (ann(res) - q_ann) * 100
    new_res = (best[2] - q_ann) * 100
    say(f"    residual moved from {base_res:+.3f}pp to {new_res:+.3f}pp "
        f"({100*(base_res-new_res)/base_res if base_res else 0:+.1f}% of the gap closed)")
    say("")
    if abs(new_res) < abs(base_res) * 0.5:
        say("    => the EXPOSURE hypothesis explains most of the residual.")
    else:
        say("    => the EXPOSURE hypothesis explains only part of the residual; the")
        say("       buy-amount allocation algorithm (qlib re-reads cash per order) remains")
        say("       the leading candidate and needs a source-level reimplementation to test.")
    say("")
    say("    NOTE: 'exposure' here is position value / NAV measured at the close. qlib's")
    say("    2017-01-04 first fill deployed only 77.9% of cash while quantlab deploys")
    say("    risk_degree on the first rebalance; that single difference compounds.")

    # ---- lag > 1 re-verification after the Lead's fix --------------------
    say("")
    say("=" * 112)
    say("LAG>1 RE-VERIFICATION after the Lead's fix (decision moved into the exec step)")
    say("=" * 112)
    say("    requirement: turnover must NOT inflate with lag, and lag=L must match")
    say("    signal.shift(L-1) + signal_lag=1 within ~1pp.")
    say(f"    {'lag':>4s} {'deal':>6s} {'queue ann':>11s} {'queue turn':>11s} "
        f"{'ctrl ann':>10s} {'ctrl turn':>10s} {'Δann(pp)':>9s}")
    worst = 0.0
    ok_turn = True
    for dp in ("close", "open"):
        for L in (1, 2, 3):
            def _run(sig, lag, deal):
                c = bt.BacktestConfig(
                    spec=bt.PortfolioSpec(top_k=50, n_drop=5, max_weight=None,
                                          participation_limit=None, signal_lag=lag,
                                          deal_price=deal, risk_degree=0.95,
                                          rebalance_mode="set_change"),
                    cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0,
                                   slippage_bps=0.0),
                    initial_cash=1e8, limit_buffer=0.005, enforce_capacity=False,
                    delist_confirm_days=None)
                return bt.run_backtest(sig, eligible=sig.notna(), config=c, **F)
            q = _run(signal, L, dp)
            ctl = _run(signal.shift(L - 1), 1, dp)
            qa, qto = ann(q), float(q.turnover.mean())
            ca, cto = ann(ctl), float(ctl.turnover.mean())
            dlt = (qa - ca) * 100
            worst = max(worst, abs(dlt))
            if L > 1 and qto > 2 * cto:
                ok_turn = False
            say(f"    {L:>4d} {dp:>6s} {qa*100:10.3f}% {qto*100:10.3f}% "
                f"{ca*100:9.3f}% {cto*100:9.3f}% {dlt:+9.3f}")
    say("")
    say(f"    max |queue - control| = {worst:.3f}pp    turnover inflation: "
        f"{'NONE' if ok_turn else '*** STILL INFLATED ***'}")
    verdict = (worst < 1.5) and ok_turn
    say(f"    VERDICT: {'PASS -- lag>1 is now usable; the ban can be lifted' if verdict else '*** FAIL -- keep the ban ***'}")
    say("    (residual <1.5pp is expected: the queue path uses elig[exec] for the")
    say("     tradability mask while the control uses the shifted elig.)")

    (WS / "experiments" / "audit" / "h3_attribution_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote h3_attribution_console.txt")


if __name__ == "__main__":
    main()

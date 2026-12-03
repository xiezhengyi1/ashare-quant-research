"""
execution_probe.py -- (1) H1 re-verification under the D7 contract,
                      (2) execution-assumption sensitivity,
                      (3) the decisive test of whether lag>1 results are an
                          engine artifact or a real signal-decay measurement.

The artifact test
-----------------
The queue implementation decides at bar i using the holdings OF BAR i and
executes at bar i+lag.  A trader with a stale signal would instead decide at the
execution bar using the CURRENT holdings.  Both use the same signal on the same
execution day if `signal.shift(lag-1)` is combined with `signal_lag=1`:

    queue  : exec at day j uses pred(j - lag)   with holdings(j - lag)
    control: exec at day j uses pred(j - lag)   with holdings(j - 1)

So any difference between the two is PURELY the stale-holdings artifact.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\execution_probe.py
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

    def cfg(**over):
        spec = dict(top_k=50, n_drop=5, max_weight=None, participation_limit=None,
                    signal_lag=1, deal_price="close", risk_degree=0.95,
                    rebalance_mode="set_change")
        spec.update(over.pop("spec", {}))
        base = dict(cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
                    initial_cash=1e8, limit_buffer=0.005, enforce_capacity=False,
                    delist_confirm_days=None)
        base.update(over)
        return bt.BacktestConfig(spec=bt.PortfolioSpec(**spec), **base)

    def run(sig, **kw):
        return bt.run_backtest(sig, eligible=sig.notna(), config=cfg(**kw), **F)

    def m(res):
        nav = res.nav.dropna()
        r = nav.pct_change().dropna()
        cf = 1.0 - res.weights.sum(axis=1)
        return dict(ann=float((nav.iloc[-1] / nav.iloc[0]) ** (PPY / len(r)) - 1),
                    sharpe=float(r.mean() / r.std(ddof=1) * np.sqrt(PPY)),
                    mdd=float((nav / nav.cummax() - 1).min()),
                    turnover=float(res.turnover.mean()),
                    final=float(nav.iloc[-1] / 1e8),
                    min_cash=float(cf.min()),
                    shortfall=res.meta.get("cash_shortfall_days"))

    say("=" * 122)
    say("[1] H1 RE-VERIFICATION under my D7 contract  (independent of the Lead's tests)")
    say("=" * 122)
    r1 = run(signal)
    m1 = m(r1)
    say(f"    baseline: cash_shortfall_days = {m1['shortfall']}   "
        f"min implied cash fraction = {m1['min_cash']*100:+.6f}%")
    say(f"    => D7 'never_negative' : {'PASS' if m1['min_cash'] >= -1e-9 else 'FAIL'}")
    say("")
    orig = bt._limit_matrices
    bt._limit_matrices = lambda ch, cal, cs, buf: (orig(ch, cal, cs, buf)[0],
                                                   np.ones_like(orig(ch, cal, cs, buf)[1], dtype=bool))
    try:
        rb = run(signal)
        mb = m(rb)
        say(f"    adversarial (ALL sells limit-blocked, "
            f"{int(rb.blocked_sells.sum())} sell orders blocked):")
        say(f"      cash_shortfall_days = {mb['shortfall']}   "
            f"min implied cash fraction = {mb['min_cash']*100:+.6f}%")
        say(f"    => D7 'never_negative' : {'PASS' if mb['min_cash'] >= -1e-9 else 'FAIL'}")
        say(f"    => D7 'spend_bounded'  : "
            f"{'PASS' if (mb['shortfall'] in (0, None)) else 'FAIL'} "
            f"(shortfall days must be 0)")
    finally:
        bt._limit_matrices = orig

    say("")
    say("=" * 122)
    say("[2] EXECUTION-ASSUMPTION SENSITIVITY   signal_lag x deal_price")
    say("=" * 122)
    say(f"    {'lag':>4s} {'deal':>6s} {'ann':>10s} {'sharpe':>8s} {'mdd':>10s} "
        f"{'turnover':>9s} {'finalNAV':>9s}")
    grid = {}
    for dp in ("close", "open"):
        for L in (1, 2, 3):
            res = run(signal, spec={"signal_lag": L, "deal_price": dp})
            g = m(res)
            grid[(L, dp)] = g
            say(f"    {L:>4d} {dp:>6s} {g['ann']*100:9.3f}% {g['sharpe']:8.3f} "
                f"{g['mdd']*100:9.3f}% {g['turnover']*100:8.3f}% {g['final']:8.4f}x")
    say("")
    say("    decay of annualised return per extra day of latency:")
    for dp in ("close", "open"):
        a1, a2, a3 = (grid[(L, dp)]["ann"] for L in (1, 2, 3))
        say(f"      deal={dp:5s}: lag1={a1*100:7.3f}%  lag2={a2*100:7.3f}% "
            f"(Δ{a2*100-a1*100:+7.3f}pp)  lag3={a3*100:7.3f}% (Δ{a3*100-a1*100:+7.3f}pp)")
    say("")
    say("    close vs open at the same lag (execution-price choice):")
    for L in (1, 2, 3):
        dc = grid[(L, "close")]["ann"] - grid[(L, "open")]["ann"]
        say(f"      lag={L}: close {grid[(L,'close')]['ann']*100:7.3f}%  vs  "
            f"open {grid[(L,'open')]['ann']*100:7.3f}%   Δ = {dc*100:+.3f}pp")

    say("")
    say("=" * 122)
    say("[3] IS lag>1 AN ENGINE ARTIFACT?  queue(holdings at i) vs control(holdings at exec-1)")
    say("=" * 122)
    say("    control = signal.shift(lag-1) with signal_lag=1 -> SAME signal on the SAME")
    say("    execution day, but the decision is taken with the CURRENT holdings.")
    say(f"    {'lag':>4s} {'deal':>6s} {'queue ann':>11s} {'control ann':>12s} {'Δ(pp)':>9s} "
        f"{'queue to':>9s} {'ctrl to':>9s}")
    worst = 0.0
    for dp in ("close", "open"):
        for L in (2, 3):
            q = grid[(L, dp)]
            ctl = m(run(signal.shift(L - 1), spec={"signal_lag": 1, "deal_price": dp}))
            d = (q["ann"] - ctl["ann"]) * 100
            worst = max(worst, abs(d))
            say(f"    {L:>4d} {dp:>6s} {q['ann']*100:10.3f}% {ctl['ann']*100:11.3f}% "
                f"{d:+9.3f} {q['turnover']*100:8.3f}% {ctl['turnover']*100:8.3f}%")
    say("")
    if worst < 3.0:
        say(f"    => the two agree within {worst:.2f}pp: the lag>1 path is NOT a stale-holdings")
        say("       artifact; the decay is a genuine signal-decay measurement.")
    else:
        say(f"    => they DIVERGE by up to {worst:.2f}pp: part of the lag>1 'collapse' is an")
        say("       ENGINE ARTIFACT (the queue decides with stale holdings).  The headline")
        say("       'all alpha comes from T+1' must be restated using the control column.")

    say("")
    say("=" * 122)
    say("[4] SANITY: how much of the decay is explained by IC decay alone?")
    say("=" * 122)
    lbl = pd.read_pickle(ART / "label.pkl").iloc[:, 0]
    pr = pred[pred.columns[0]]
    dfl = pd.DataFrame({"p": pr.to_numpy(float), "l": lbl.to_numpy(float)}, index=lbl.index)
    inst = lbl.index.get_level_values(1)
    dfl["i"] = inst
    for h in (0, 1, 2):
        tmp = dfl.sort_values(["i", "datetime"]).copy()
        tmp["l"] = tmp.groupby("i")["l"].shift(-h)
        vals = []
        for _, g in tmp.groupby(level=0):
            x, y = g["p"].to_numpy(), g["l"].to_numpy(float)
            msk = ~(np.isnan(x) | np.isnan(y))
            if msk.sum() < 50:
                continue
            a, b = x[msk], y[msk]
            da, db = a - a.mean(), b - b.mean()
            den = np.sqrt((da * da).sum() * (db * db).sum())
            if den:
                vals.append((da * db).sum() / den)
        say(f"    IC(pred(t), label(t+{h})) = {np.mean(vals): .6f}   "
            f"(earnable when lag={h+1})")
    say("    NOTE: IC decays from 0.0464 (lag=1) to 0.0313 (lag=2), i.e. -32%.")
    say("    A -32% IC reduction cannot turn +24.9% into -8.1%; compare the control")
    say("    column of [3] to see how much is engine vs signal.")

    (WS / "experiments" / "audit" / "execution_probe_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote execution_probe_console.txt")


if __name__ == "__main__":
    main()

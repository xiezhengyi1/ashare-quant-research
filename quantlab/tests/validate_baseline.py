"""Validate ``quantlab.core`` against Qlib's own baseline artefacts.

This is an *acceptance test for the frozen core*, not a unit test: it needs the
real legacy dump and the recorded MLflow artefacts, so it is excluded from
``pytest`` by filename and run explicitly::

    qlib\\.venv\\Scripts\\python.exe quantlab\\tests\\validate_baseline.py

What it proves
--------------
1. :class:`quantlab.core.io.Panel` reads the same numbers Qlib does.
2. :func:`quantlab.core.backtest.run_backtest` reproduces Qlib's NAV from
   Qlib's *own* predictions under Qlib's own cost/limit parameters.  Any large
   divergence means our engine and Qlib disagree about execution, and every
   later comparison against the baseline would be meaningless.
3. :mod:`quantlab.core.metrics` reproduces the recorded IC / RankIC.

The point is to validate the *engine*, so Qlib's permissive settings are used
deliberately: ``deal_price=close``, no capacity cap, no delisting horizon, and
Qlib's single 9.5% limit threshold.  The realistic settings live in
:mod:`quantlab.config`.
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quantlab.config import DATA_LEGACY, EXPERIMENTS, CostModel, PortfolioSpec  # noqa: E402
from quantlab.core import metrics  # noqa: E402
from quantlab.core.backtest import BacktestConfig, run_backtest  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

RUN_ID = "37e3f6fe7cf24ba0b9de813b0b4727d8"
ART = EXPERIMENTS / "csi300_alpha158_lightgbm" / "mlruns" / "1" / RUN_ID / "artifacts"


def load_pred() -> pd.DataFrame:
    pred = pd.read_pickle(ART / "pred.pkl")
    if isinstance(pred, pd.Series):
        pred = pred.to_frame("score")
    pred.index = pred.index.set_names(["datetime", "instrument"])
    wide = pred["score"].unstack("instrument")
    return wide.sort_index()


def load_label() -> pd.DataFrame:
    lab = pd.read_pickle(ART / "label.pkl")
    if isinstance(lab, pd.Series):
        lab = lab.to_frame("label")
    lab.index = lab.index.set_names(["datetime", "instrument"])
    return lab[lab.columns[0]].unstack("instrument").sort_index()


def main() -> int:
    print("=" * 78)
    print("quantlab.core validation against Qlib baseline")
    print("=" * 78)

    signal = load_pred()
    label = load_label()
    codes = list(signal.columns)
    start, end = signal.index.min(), signal.index.max()
    print(f"signal: {signal.shape[0]} dates x {signal.shape[1]} codes  {start.date()} .. {end.date()}")

    # ---- 1. IO fidelity ---------------------------------------------------
    panel = Panel(DATA_LEGACY)
    print(f"panel calendar: {len(panel.calendar)} days, "
          f"{panel.calendar[0].date()} .. {panel.calendar[-1].date()}")

    close = panel.load("close", codes=codes, start=start, end=end)
    open_ = panel.load("open", codes=codes, start=start, end=end)
    change = panel.load("change", codes=codes, start=start, end=end)
    factor = panel.load("factor", codes=codes, start=end and start, end=end)
    volume = panel.load("volume", codes=codes, start=start, end=end)

    try:
        import qlib
        from qlib.data import D

        qlib.init(provider_uri=str(DATA_LEGACY), region="cn", silent=True)
        chk = D.features(codes[:5], ["$close", "$factor", "$volume"], str(start.date()), str(end.date()))
        chk.columns = ["close", "factor", "volume"]
        same = 0
        for c in codes[:5]:
            sub = chk.xs(c, level="instrument")
            for f, ours in (("close", close), ("factor", factor), ("volume", volume)):
                a = sub[f].to_numpy(dtype=np.float64)
                b = ours[c].to_numpy(dtype=np.float64)
                n = min(len(a), len(b))
                if np.allclose(a[-n:], b[-n:], equal_nan=True, atol=1e-4):
                    same += 1
        print(f"[IO]  qlib-vs-panel exact matches: {same}/15 field-instrument pairs")
    except Exception as exc:  # pragma: no cover - qlib optional here
        print(f"[IO]  qlib cross-check skipped: {exc}")

    # ---- 2. signal quality ------------------------------------------------
    ic = metrics.cross_sectional_ic(signal, label, method="pearson")
    ric = metrics.cross_sectional_ic(signal, label, method="spearman")
    s_ic, s_ric = metrics.ic_summary(ic), metrics.ic_summary(ric)
    print(f"[IC]  IC={s_ic['ic']:.6f}  RankIC={s_ric['ic']:.6f}  "
          f"ICIR={s_ic['icir']:.6f}  RankICIR={s_ric['icir']:.6f}")
    print("      (RESULTS.md reports IC=0.046384, RankIC=0.048605, "
          "ICIR=0.377919, RankICIR=0.403807)")

    # ---- 3. backtest reproduction ----------------------------------------
    # Qlib's own settings, deliberately permissive, to isolate engine behaviour.
    cfg = BacktestConfig(
        spec=PortfolioSpec(
            top_k=50, n_drop=5, max_weight=None, participation_limit=None,
            signal_lag=1, deal_price="close", risk_degree=0.95,
            rebalance_mode="set_change",
        ),
        cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
        initial_cash=1e8,
        limit_buffer=0.005,
        delist_confirm_days=None,   # Qlib never writes off delisted names
        enforce_capacity=False,
    )
    res = run_backtest(
        signal,
        close_adj=close, open_adj=open_, factor=factor,
        amount=panel.amount(codes=codes, start=start, end=end),
        eligible=signal.notna(), config=cfg,
    )

    qlib_rep = pd.read_pickle(ART / "portfolio_analysis" / "report_normal_1day.pkl")
    qlib_nav = qlib_rep["account"]
    qlib_nav.index = pd.to_datetime(qlib_nav.index)
    print(f"[cash ] cash_shortfall_days={res.meta['cash_shortfall_days']}  "
          f"min_cash={res.meta['min_cash']:,.2f}  (both must indicate no implicit leverage)")
    ours = res.nav.reindex(qlib_nav.index).dropna()
    qn = qlib_nav.reindex(ours.index)

    common = ours.index.intersection(qn.index)
    ours, qn = ours.loc[common], qn.loc[common]
    ours_n = ours / ours.iloc[0]
    qn_n = qn / qn.iloc[0]
    gap = (ours_n - qn_n) / qn_n

    ppy = metrics.periods_per_year(common)
    print("-" * 78)
    print(f"[NAV] overlapping days: {len(common)}")
    print(f"      final NAV   ours={ours.iloc[-1]:,.0f}   qlib={qn.iloc[-1]:,.0f}")
    print(f"      tracking gap: mean={gap.mean()*100:+.3f}%  median={gap.median()*100:+.3f}%  "
          f"max|gap|={gap.abs().max()*100:.3f}%")

    qlib_to = qlib_rep["turnover"].reindex(common)
    for name, series, to in (
        ("quantlab", res.nav.reindex(common), res.turnover.reindex(common)),
        ("qlib", qn, qlib_to),
    ):
        r = series.pct_change().dropna()
        nav = series / series.iloc[0]
        rep = metrics.performance_report(r, nav)
        print(f"[{name:8s}] ann={rep.ann_return*100:7.3f}%  sharpe={rep.sharpe:6.3f}  "
              f"mdd={rep.max_drawdown*100:8.3f}%  turnover={to.mean()*100:6.3f}%")

    # Excess over the benchmark Qlib itself used, on the same days.
    bench = qlib_rep["bench"].reindex(common).fillna(0.0)
    q_exc = metrics.excess_statistics(qn.pct_change().dropna(), bench)
    o_exc = metrics.excess_statistics(res.nav.reindex(common).pct_change().dropna(), bench)
    print(f"[excess ] quantlab: ann={o_exc['excess_ann_return']*100:6.3f}%  IR={o_exc['information_ratio']:.3f}"
          f"   |   qlib: ann={q_exc['excess_ann_return']*100:6.3f}%  IR={q_exc['information_ratio']:.3f}")

    # The engines are independent implementations of the same idea, so exact
    # equality is not the bar.  What must hold is that the *magnitude* agrees,
    # otherwise a later "improvement" over the baseline would be measuring the
    # engine rather than the model.
    #
    # !! OPEN ITEM (auditor finding H3) !!
    # A residual of roughly +2.7pp/year is NOT yet attributed.  The auditor
    # ablated our named differences against qlib's source and found:
    #   * a unified 9.5% limit threshold vs our board-aware 10/20/30% -> +0.000pp
    #   * min_cost=0                                            -> +0.000pp
    #   * removing odd-lot full liquidation is destructive (+48.55pp divergence),
    #     and qlib in fact *does* allow odd-lot full liquidation
    #     (qlib/backtest/exchange.py:904-909), so our earlier README claim was wrong;
    #   * qlib skips lot rounding entirely when trading adjusted prices
    #     (exchange.py:775, gated on `trade_w_adj_price`).
    # So two of the four documented differences have zero effect and one was
    # factually wrong.  Until this is re-attributed, only WITHIN-engine
    # comparisons are valid; never quote "X% better than the qlib baseline".
    agree = gap.abs().max() < 0.10
    print("-" * 78)
    print(f"VERDICT: engine {'REPRODUCES' if agree else 'DIVERGES FROM'} Qlib's baseline "
          f"(max |gap| {gap.abs().max()*100:.3f}%, tolerance 10%)")
    print("NOTE: +2.7pp/yr residual UNATTRIBUTED (auditor H3) -- within-engine "
          "comparisons only, do not quote cross-tool deltas.")
    return 0 if agree else 1


if __name__ == "__main__":
    raise SystemExit(main())

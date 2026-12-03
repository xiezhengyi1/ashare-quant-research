"""Execution-assumption grid + cost sensitivity + 2021 PIT sensitivity.

Runs entirely off a SAVED prediction file, so no model is refitted: every
difference below is a pure execution/cost effect.

  * signal_lag in {1,2,3} x deal_price in {open,close}, with and without cost
  * cost x {0.5, 1, 2}
  * yearly breakdown and an explicit 2021 window check (the shipped csi300.txt
    is known to carry 2021-06-30 -> 2021-08-02 look-ahead, so 2021 is reported
    both included and excluding that window)

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_exec_cost_sensitivity.py
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.alpha import core_runner as CR  # noqa: E402
from quantlab.alpha import portfolios as port_mod  # noqa: E402
from quantlab.alpha import v2data as vd  # noqa: E402
from quantlab.config import CostModel, PortfolioSpec  # noqa: E402
from quantlab.core import metrics as M  # noqa: E402
from quantlab.core.backtest import BacktestConfig, run_backtest  # noqa: E402

ANCHOR = "csi300_h10_ndrop1"
BASE_CFG = {
    "data": {"provider_uri": "data/qlib/cn_data_v2", "start": "2005-01-04", "end": "2023-12-31",
             "base_market": "csi300", "exclude_bj": True,
             "universe": {"min_listed_days": 250, "min_raw_price": 1.0, "max_raw_price": 1e6,
                          "liquidity_window": 60, "drop_illiquid_quantile": 0.0, "top_n": 0,
                          "cooldown_days": 60}},
    "features": {"vwap": "real"},
    "label": {"kind": "next", "horizon": 10},
}
OUT = CR.OUT_ROOT / "_sensitivity"


def rebacktest(sig: pd.DataFrame, base: vd.BaseData, *, lag=1, deal="open", cost_scale=1.0,
               zero_cost=False, top_k=50, n_drop=1, max_weight=0.05, rebalance="set_change"):
    dates = sig.index
    codes = list(sig.columns)
    f = base.frames
    sl = lambda k: f[k].reindex(index=dates, columns=codes)  # noqa: E731
    if zero_cost:
        cost = CostModel(buy_cost=0.0, sell_cost=0.0, min_cost=0.0, slippage_bps=0.0)
    else:
        cost = CostModel().scaled(cost_scale)
    spec = PortfolioSpec(top_k=top_k, n_drop=n_drop, max_weight=max_weight,
                         participation_limit=0.10, signal_lag=lag, deal_price=deal,
                         risk_degree=0.95, rebalance_mode=rebalance)
    close_adj = sl("close"); open_adj = sl("open")
    amount = close_adj * sl("volume") * base.volume_scale
    elig = base.wide_universe().reindex(index=dates, columns=codes)
    res = run_backtest(sig, close_adj=close_adj, open_adj=open_adj, change=None,
                       factor=sl("factor"), amount=amount, eligible=elig,
                       config=BacktestConfig(spec=spec, cost=cost), weight_fn=port_mod.make_weight_fn(
                           {"weight_fn": "topk_dropout", "top_k": top_k, "n_drop": n_drop,
                            "max_weight": max_weight}))
    perf = M.performance_report(res.returns, res.nav, turnover=res.turnover, cost=res.cost)
    bench = CR.load_benchmark_returns(base, dates)[0]
    pool = CR.pool_ew_returns(base, dates, codes)
    e = M.excess_statistics(res.returns, bench)
    ep = M.excess_statistics(res.returns, pool)
    return res, perf, e, ep, bench, pool


def main():
    t0 = time.time()
    cfg = vd.deep_update(vd.default_cfg(), BASE_CFG)
    base = vd.build_base(cfg, verbose=True)
    sig = pd.read_parquet(CR.OUT_ROOT / ANCHOR / "pred.parquet")
    print(f"[sens] anchor={ANCHOR} signal {sig.shape} {sig.index[0].date()}..{sig.index[-1].date()}")

    # label for IC (unchanged by execution assumptions)
    y = vd.build_label(base, cfg["label"])
    yy = pd.DataFrame(y.reshape(-1), index=base.long.t_idx, columns=["y"]) if False else None
    lab_wide = pd.DataFrame(base.long.scatter(y), index=base.calendar, columns=base.codes)
    lab_wide = lab_wide.reindex(index=sig.index, columns=sig.columns)
    ic = M.ic_summary(M.cross_sectional_ic(sig, lab_wide, method="pearson"))
    ric = M.ic_summary(M.cross_sectional_ic(sig, lab_wide, method="spearman"))
    print(f"[sens] IC={ic['ic']:.4f} RankIC={ric['ic']:.4f}  (IC is independent of execution assumptions)")

    rows = []
    # ---------- execution grid ----------
    for lag in (1, 2, 3):
        for deal in ("open", "close"):
            for zero in (False, True):
                res, perf, e, ep, bench, pool = rebacktest(sig, base, lag=lag, deal=deal, zero_cost=zero)
                rows.append(dict(table="exec", lag=lag, deal=deal, cost="zero" if zero else "real",
                                 ann=perf.ann_return, sharpe=perf.sharpe, mdd=perf.max_drawdown,
                                 turn=perf.avg_daily_turnover,
                                 cost_drag=0.0 if zero else perf.total_cost_ratio / max(perf.n_days, 1) * M.periods_per_year(res.returns.dropna().index),
                                 exc_hs300=e["excess_ann_return"], ir_hs300=e["information_ratio"],
                                 exc_pool=ep["excess_ann_return"], ir_pool=ep["information_ratio"],
                                 t_nw=e["excess_t_nw"], cash_shortfall=int(res.meta.get("cash_shortfall_days", -1))))
                print(f"[exec] lag={lag} deal={deal:5s} cost={'zero' if zero else 'real'} "
                      f"ann={perf.ann_return*100:7.2f}% excHS300={e['excess_ann_return']*100:7.2f}% "
                      f"IR={e['information_ratio']:6.3f} turn={perf.avg_daily_turnover*100:5.2f}%")

    # ---------- cost sensitivity ----------
    for k in (0.0, 0.5, 1.0, 2.0):
        res, perf, e, ep, bench, pool = rebacktest(sig, base, cost_scale=k, zero_cost=(k == 0.0))
        rows.append(dict(table="cost", cost_mult=k, ann=perf.ann_return, sharpe=perf.sharpe,
                         mdd=perf.max_drawdown, turn=perf.avg_daily_turnover,
                         cost_drag=perf.total_cost_ratio / max(perf.n_days, 1) * M.periods_per_year(res.returns.dropna().index),
                         exc_hs300=e["excess_ann_return"], ir_hs300=e["information_ratio"],
                         exc_pool=ep["excess_ann_return"], ir_pool=ep["information_ratio"],
                         t_nw=e["excess_t_nw"], cash_shortfall=int(res.meta.get("cash_shortfall_days", -1))))
        print(f"[cost] x{k}: ann={perf.ann_return*100:7.2f}% excHS300={e['excess_ann_return']*100:7.2f}% "
              f"IR={e['information_ratio']:6.3f} excPOOL={ep['excess_ann_return']*100:7.2f}%")

    # ---------- yearly + 2021 window sensitivity (anchor: lag1/open/real cost) ----------
    res, perf, e, ep, bench, pool = rebacktest(sig, base)
    s, b, p = res.returns, bench, pool
    ppy = M.periods_per_year(s.dropna().index)
    print(f"\n[sens] anchor ppy={ppy:.1f}")
    yb = M.yearly_breakdown(s, b)
    yb["excess_hs300"] = yb["return"] - yb["benchmark_return"]
    pool_y = pool.groupby(pool.index.year).apply(lambda x: M.ann_return(x, M.periods_per_year(x.index)))
    yb["pool_ew"] = pool_y
    yb["excess_pool"] = yb["return"] - yb["pool_ew"]
    print(yb[["return", "benchmark_return", "excess_hs300", "pool_ew", "excess_pool", "max_dd"]].to_string())

    mask_2021 = (s.index >= "2021-06-30") & (s.index <= "2021-08-02")
    for tag, keep in (("full", np.ones(len(s), bool)), ("excl_2021Q3_lookahead", ~mask_2021)):
        ss, bb, pp = s[keep], b[keep], p[keep]
        ee = M.excess_statistics(ss, bb); epp = M.excess_statistics(ss, pp)
        print(f"[2021sens] {tag:24s} ann={M.ann_return(ss, M.periods_per_year(ss.index))*100:7.2f}% "
              f"excHS300={ee['excess_ann_return']*100:7.2f}% IR={ee['information_ratio']:6.3f} "
              f"excPOOL={epp['excess_ann_return']*100:7.2f}% IR={epp['information_ratio']:6.3f}")

    # ---------- bootstrap CI on the excess ----------
    for tag, series in (("excess_vs_HS300", (s - b).dropna()), ("excess_vs_POOL", (s - p).dropna())):
        ci = M.stationary_bootstrap_ci(series, lambda a: float(np.mean(a) * 243), n_boot=4000, mean_block=20)
        ci_nav = M.stationary_bootstrap_ci(series, lambda a: float(np.prod(1 + a) ** (243 / len(a)) - 1),
                                           n_boot=4000, mean_block=20)
        print(f"[boot] {tag:16s} ann_mean CI=[{ci['lo']*100:6.2f}%, {ci['hi']*100:6.2f}%]  "
              f"geom_ann CI=[{ci_nav['lo']*100:6.2f}%, {ci_nav['hi']*100:6.2f}%]  point={ci_nav['stat']*100:6.2f}%")

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_json(OUT / "exec_cost_sensitivity.json", orient="records", indent=2)
    yb.to_csv(OUT / "yearly_anchor.csv")
    print(f"\n[sens] saved -> {OUT}   total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

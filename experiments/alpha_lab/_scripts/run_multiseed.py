"""P0-1: multi-seed replication of the CSI300 alpha anchor.

Same data, same folds, same portfolio -- only the LightGBM RNG seed changes
(bagging + feature-fraction sampling), so the spread is pure model-fitting noise.
Then a pooled bootstrap CI on the POOL-EW excess, which is the only honest
"stock-selection alpha" number (the book is ~equal-weight, so the equal-weight
pool is its fair opportunity set).

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_multiseed.py
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.alpha import core_runner as CR  # noqa: E402
from quantlab.alpha import leaderboard, v2data as vd  # noqa: E402
from quantlab.core import metrics as M  # noqa: E402

ANCHOR = {
    "name": "csi300_h10_ndrop1_s42",
    "data": {"provider_uri": "data/qlib/cn_data_v2", "start": "2005-01-04", "end": "2023-12-31",
             "base_market": "csi300", "exclude_bj": True,
             "universe": {"min_listed_days": 250, "min_raw_price": 1.0, "max_raw_price": 1e6,
                          "liquidity_window": 60, "drop_illiquid_quantile": 0.0, "top_n": 0,
                          "cooldown_days": 60}},
    "features": {"vwap": "real", "extra": [], "winsor_mad": 5.0, "ts_norm": "none",
                 "cs_norm": "zscore", "neutralize": "none", "select": "none", "drop_dead": True},
    "label": {"kind": "next", "horizon": 10},
    "cv": {"test_start": "2015-01-01", "test_end": "2023-12-31", "valid_span": 250,
           "test_span": 250, "step": 250, "embargo_days": 5, "label_horizon": 21,
           "mode": "expanding", "min_train": 500},
    "model": {"kind": "lgbm", "params": {}, "num_boost_round": 1000, "early_stopping_rounds": 50},
    "portfolio": {"weight_fn": "topk_dropout", "top_k": 50, "n_drop": 1, "max_weight": 0.05,
                  "signal_lag": 1, "deal_price": "open", "risk_degree": 0.95,
                  "rebalance_mode": "set_change", "participation_limit": 0.10},
    "cost": {"scale": 1.0},
}

SEEDS = [42, 7, 2024, 99, 123]

if __name__ == "__main__":
    t0 = time.time()
    rows = []
    for s in SEEDS:
        cfg = vd.deep_update(ANCHOR, {
            "name": f"csi300_h10_ndrop1_s{s}",
            "seed": s,
            "model": {"params": {"seed": s, "bagging_seed": s + 1, "feature_fraction_seed": s + 2,
                                 "data_random_seed": s + 3}},
        })
        try:
            r = CR.run_experiment(cfg)
        except Exception:
            import traceback
            traceback.print_exc()
            continue
        p, e, ep = r["portfolio"], r["excess"], r["excess_vs_pool"]
        rows.append(dict(seed=s, ic=r["signal"]["ic"], rank_ic=r["signal"]["rank_ic"],
                         ann=p["ann_return"], exc_hs300=e["excess_ann_return"],
                         exc_pool=ep["excess_ann_return"], ir_pool=ep["information_ratio"],
                         mdd=p["max_drawdown"], turn=p["avg_daily_turnover"],
                         cost_drag=p["ann_cost_drag"], sharpe=p["sharpe"]))
        print(f"[seed {s}] IC={rows[-1]['ic']:.4f} ann={rows[-1]['ann']*100:6.2f}% "
              f"excHS300={rows[-1]['exc_hs300']*100:6.2f}% excPOOL={rows[-1]['exc_pool']*100:6.2f}% "
              f"IR_pool={rows[-1]['ir_pool']:.3f} mdd={rows[-1]['mdd']*100:6.2f}%", flush=True)

    df = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("MULTI-SEED SUMMARY (mean +/- std over seeds)")
    print("=" * 78)
    for c in ["ic", "rank_ic", "ann", "exc_hs300", "exc_pool", "ir_pool", "mdd", "turn"]:
        print(f"  {c:12s} {df[c].mean():+9.4f}  +/- {df[c].std(ddof=1):.4f}")
    out = CR.OUT_ROOT / "_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "multiseed.csv", index=False)

    # pooled bootstrap on the pool-ew excess, concatenating all seeds' series
    pooled = []
    for s in SEEDS:
        p = CR.OUT_ROOT / f"csi300_h10_ndrop1_s{s}" / "report.parquet"
        if p.exists():
            rep = pd.read_parquet(p)
            pooled.append((rep["returns"] - rep["bench"]).dropna())
    if pooled:
        allx = pd.concat(pooled)
        ci_pool = M.stationary_bootstrap_ci(allx, lambda a: float(np.prod(1 + a) ** (243 / len(a)) - 1),
                                            n_boot=4000, mean_block=20, seed=7)
        print(f"\n  pooled excess-vs-HS300: point={ci_pool['stat']*100:.2f}% "
              f"CI=[{ci_pool['lo']*100:.2f}%, {ci_pool['hi']*100:.2f}%]")
    print(leaderboard.write_leaderboard(baseline_name="csi300_h10_ndrop1_s42"))
    print(f"TOTAL {time.time()-t0:.0f}s")

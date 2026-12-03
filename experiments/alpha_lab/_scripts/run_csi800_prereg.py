"""Pre-registered csi800 generalisation test (see PREREGISTRATION_csi800.md).

4 configs x 3 seeds, pool csi800, everything else identical to the csi300
champion.  Held-out 2024+ is NOT used (runner asserts this).

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_csi800_prereg.py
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

POOL = "csi800"

BASE = {
    "name": "csi800_base_s42",
    "data": {"provider_uri": "data/qlib/cn_data_v2", "start": "2005-01-04", "end": "2023-12-31",
             "base_market": POOL, "exclude_bj": True,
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

CONFIGS = [
    ("csi800_base", {}),
    ("csi800_voladj", {"label": {"kind": "next", "horizon": 10, "vol_adj": True}}),
    ("csi800_rank", {"label": {"kind": "next", "horizon": 10, "rank": True}}),
    ("csi800_neutral", {"features": {"vwap": "real", "extra": [], "winsor_mad": 5.0, "ts_norm": "none",
                                     "cs_norm": "zscore", "neutralize": "style", "select": "none",
                                     "drop_dead": True}}),
]
SEEDS = [42, 7, 2024]


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    for cname, over in CONFIGS:
        for s in SEEDS:
            cfg = vd.deep_update(BASE, vd.deep_update(over, {
                "name": f"{cname}_s{s}", "seed": s,
                "model": {"params": {"seed": s, "bagging_seed": s + 1,
                                     "feature_fraction_seed": s + 2, "data_random_seed": s + 3}},
            }))
            try:
                r = CR.run_experiment(cfg)
            except Exception:
                import traceback
                traceback.print_exc()
                continue
            p, e, ep = r["portfolio"], r["excess"], r["excess_vs_pool"]
            rows.append(dict(config=cname, seed=s, ic=r["signal"]["ic"], rank_ic=r["signal"]["rank_ic"],
                             ann=p["ann_return"], exc_hs300=e["excess_ann_return"],
                             exc_pool=ep["excess_ann_return"], ir_pool=ep["information_ratio"],
                             t_nw_pool=ep["excess_t_nw"], mdd=p["max_drawdown"],
                             turn=p["avg_daily_turnover"], cost_drag=p["ann_cost_drag"],
                             pool_ew_ann=ep["pool_ann_return"], sharpe=p["sharpe"]))
            print(f"[{cname} s{s}] IC={r['signal']['ic']:.4f} ann={p['ann_return']*100:6.2f}% "
                  f"excPOOL={ep['excess_ann_return']*100:6.2f}% IR={ep['information_ratio']:6.3f} "
                  f"t={ep['excess_t_nw']:5.2f} mdd={p['max_drawdown']*100:6.2f}%", flush=True)

    df = pd.DataFrame(rows)
    out = CR.OUT_ROOT / "_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "csi800_prereg.csv", index=False)
    print("\n" + "=" * 92)
    print("PRE-REGISTERED csi800 RESULT (mean +/- std over 3 seeds)")
    print("=" * 92)
    if len(df):
        g = df.groupby("config").agg(
            ic=("ic", "mean"), ann=("ann", "mean"), exc_hs300=("exc_hs300", "mean"),
            exc_pool=("exc_pool", "mean"),
            exc_pool_std=("exc_pool", "std"), ir_pool=("ir_pool", "mean"),
            t_nw=("t_nw_pool", "mean"), mdd=("mdd", "mean"), turn=("turn", "mean"),
            cost_drag=("cost_drag", "mean"), pool_ew=("pool_ew_ann", "mean"),
        )
        print(g.to_string())
        print("\n  per-seed sign consistency (exc_pool):")
        for cname, sub in df.groupby("config"):
            signs = np.sign(sub["exc_pool"].to_numpy())
            print(f"    {cname:18s} seeds={list(sub['seed'])} exc_pool="
                  f"{[round(x*100,2) for x in sub['exc_pool']]}  all_same_sign={len(set(signs))==1}")
        print(f"\n  csi800 pool EW ann (mean over runs) = {df['pool_ew_ann'].mean()*100:.2f}%")
    print(f"TOTAL {time.time()-t0:.0f}s")
    print(leaderboard.write_leaderboard(baseline_name="csi300_h10_ndrop1"))

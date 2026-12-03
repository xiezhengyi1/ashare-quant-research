"""LEAD-AUTHORISED FINAL RUN (option A, single config, hard-bounded).

One change only: label `CSRankNorm` (cross-sectional rank of the forward return),
applied to the **csi300** primary pool.  In-sample 2015-01 -> 2023-12 ONLY;
the 2024-2026 hold-out is never touched (runner asserts audit.allow_holdout=False).

Purpose (per the Lead): determine whether the earlier "no detectable alpha"
verdict was partly an artefact of a model that never trained (early stopping at
iteration 1-5), rather than a property of the data.

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_rank_csi300_final.py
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

CFG = {
    "name": "csi300_rank_h10_ndrop1_s42",
    "data": {"provider_uri": "data/qlib/cn_data_v2", "start": "2005-01-04", "end": "2023-12-31",
             "base_market": "csi300", "exclude_bj": True,
             "universe": {"min_listed_days": 250, "min_raw_price": 1.0, "max_raw_price": 1e6,
                          "liquidity_window": 60, "drop_illiquid_quantile": 0.0, "top_n": 0,
                          "cooldown_days": 60}},
    "features": {"vwap": "real", "extra": [], "winsor_mad": 5.0, "ts_norm": "none",
                 "cs_norm": "zscore", "neutralize": "none", "select": "none", "drop_dead": True},
    # >>> the single authorised change: cross-sectional rank label <<<
    "label": {"kind": "next", "horizon": 10, "rank": True},
    "cv": {"test_start": "2015-01-01", "test_end": "2023-12-31", "valid_span": 250,
           "test_span": 250, "step": 250, "embargo_days": 5, "label_horizon": 21,
           "mode": "expanding", "min_train": 500},
    "model": {"kind": "lgbm", "params": {}, "num_boost_round": 1000, "early_stopping_rounds": 50},
    "portfolio": {"weight_fn": "topk_dropout", "top_k": 50, "n_drop": 1, "max_weight": 0.05,
                  "signal_lag": 1, "deal_price": "open", "risk_degree": 0.95,
                  "rebalance_mode": "set_change", "participation_limit": 0.10},
    "cost": {"scale": 1.0},
}

# in-sample comparison group: the same 5 seeds WITHOUT the rank label
REF_SEEDS = {42: -1.17, 7: +2.84, 2024: -3.61, 99: -3.03, 123: -0.07}  # excPOOL %, pool=csi300
SEEDS = [42, 7, 2024, 99, 123]

if __name__ == "__main__":
    t0 = time.time()
    rows = []
    for s in SEEDS:
        cfg = vd.deep_update(CFG, {"name": f"csi300_rank_h10_ndrop1_s{s}", "seed": s,
                                   "model": {"params": {"seed": s, "bagging_seed": s + 1,
                                                        "feature_fraction_seed": s + 2,
                                                        "data_random_seed": s + 3}}})
        try:
            r = CR.run_experiment(cfg)
        except Exception:
            import traceback
            traceback.print_exc()
            continue
        p, e, ep, sg = r["portfolio"], r["excess"], r["excess_vs_pool"], r["signal"]
        bi = [f["best_iteration"] for f in r["folds"]]
        rows.append(dict(seed=s, ic=sg["ic"], rank_ic=sg["rank_ic"], icir=sg["icir"],
                         ann=p["ann_return"], exc_hs300=e["excess_ann_return"],
                         exc_pool=ep["excess_ann_return"], ir_pool=ep["information_ratio"],
                         t_nw=ep["excess_t_nw"], mdd=p["max_drawdown"],
                         turn=p["avg_daily_turnover"], cost_drag=p["ann_cost_drag"],
                         pool_ew_ann=ep["pool_ann_return"], sharpe=p["sharpe"],
                         best_iter_median=float(np.median(bi)), best_iter_min=int(np.min(bi)),
                         best_iter_max=int(np.max(bi)), best_iter=bi))
        print(f"[rank csi300 s{s}] IC={sg['ic']:.4f} RIC={sg['rank_ic']:.4f} ann={p['ann_return']*100:6.2f}% "
              f"excPOOL={ep['excess_ann_return']*100:6.2f}% IR={ep['information_ratio']:6.3f} "
              f"t={ep['excess_t_nw']:5.2f} mdd={p['max_drawdown']*100:6.2f}% "
              f"best_iter={bi}", flush=True)

    df = pd.DataFrame(rows)
    out = CR.OUT_ROOT / "_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "rank_csi300_final.csv", index=False)

    print("\n" + "=" * 96)
    print("LEAD-AUTHORISED FINAL: CSRankNorm label on csi300, in-sample 2015-2023, 5 seeds")
    print("=" * 96)
    if len(df):
        print(f"  pool-EW excess   mean={df['exc_pool'].mean()*100:+.2f}%  "
              f"std={df['exc_pool'].std(ddof=1)*100:.2f}%  "
              f"same_sign={len(set(np.sign(df['exc_pool'])))}/2  "
              f"mean NW t={df['t_nw'].mean():+.2f}")
        print(f"  IC               mean={df['ic'].mean():.4f}  std={df['ic'].std(ddof=1):.4f}   "
              f"(reference, no-rank: 0.0184 +/- 0.0015)")
        print(f"  RankIC           mean={df['rank_ic'].mean():.4f}  std={df['rank_ic'].std(ddof=1):.4f}")
        print(f"  abs ann          mean={df['ann'].mean()*100:+.2f}%  std={df['ann'].std(ddof=1)*100:.2f}%")
        print(f"  exc vs HS300     mean={df['exc_hs300'].mean()*100:+.2f}%")
        print(f"  csi300 pool EW   mean={df['pool_ew_ann'].mean()*100:+.2f}%")
        print(f"  MDD              mean={df['mdd'].mean()*100:.2f}%")
        print(f"  turn / cost      {df['turn'].mean()*100:.2f}%  /  {df['cost_drag'].mean()*100:.2f}%/yr")
        print(f"  best_iteration   medians={[int(x) for x in df['best_iter_median']]}  "
              f"range=[{df['best_iter_min'].min()}, {df['best_iter_max'].max()}]")
        print("\n  per-seed pool-EW excess (rank vs no-rank reference):")
        for _, rr in df.iterrows():
            ref = REF_SEEDS.get(int(rr["seed"]))
            print(f"    seed {int(rr['seed']):5d}: rank={rr['exc_pool']*100:+6.2f}%   "
                  f"no-rank={ref:+6.2f}%   delta={(rr['exc_pool']*100-ref):+6.2f}pp")
    print(f"TOTAL {time.time()-t0:.0f}s")
    print(leaderboard.write_leaderboard(baseline_name="csi300_h10_ndrop1"))

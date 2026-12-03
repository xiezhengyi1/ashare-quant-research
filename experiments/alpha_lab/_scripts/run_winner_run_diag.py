"""P0-1b: is the n_drop=1 gain real selection alpha, or an uncontrolled
"let winners run" style exposure?

Three tests, all reusing the frozen prediction file (no refit):
  1. concentration: effective N = 1/sum(w^2), weight p50/p95/max, count(w > 5%)
  2. drift: effective N in the first 2 years vs the last 2 years
  3. control: force daily rebalancing to equal weight (target_weights) with the
     SAME selection rule.  If the return collapses, the gain was style, not skill.

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_winner_run_diag.py
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPTS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.alpha import core_runner as CR  # noqa: E402
from quantlab.alpha import v2data as vd  # noqa: E402
from quantlab.core import metrics as M  # noqa: E402
from run_exec_cost_sensitivity import BASE_CFG, rebacktest  # noqa: E402

ANCHOR = "csi300_h10_ndrop1"


def weight_stats(W: pd.DataFrame, tag: str):
    w = W.to_numpy(dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    tot = w.sum(axis=1)
    wn = np.divide(w, tot[:, None], out=np.zeros_like(w), where=tot[:, None] > 0)
    n_eff = 1.0 / np.maximum((wn ** 2).sum(axis=1), 1e-12)
    mx = wn.max(axis=1)
    pos = wn[wn > 0]
    p50, p95 = np.percentile(pos, 50), np.percentile(pos, 95)
    n_gt5 = (wn > 0.05).sum(axis=1)
    print(f"  {tag}: effN mean={n_eff.mean():.1f} p10={np.percentile(n_eff,10):.1f} "
          f"p90={np.percentile(n_eff,90):.1f} | w p50={p50*100:.2f}% p95={p95*100:.2f}% "
          f"max_mean={mx.mean()*100:.2f}% max_max={mx.max()*100:.2f}% | #(w>5%) mean={n_gt5.mean():.2f}")
    return pd.Series(n_eff, index=W.index)


def main():
    t0 = time.time()
    cfg = vd.deep_update(vd.default_cfg(), BASE_CFG)
    base = vd.build_base(cfg, verbose=False)
    sig = pd.read_parquet(CR.OUT_ROOT / ANCHOR / "pred.parquet")

    print("=" * 90)
    print("TEST 1+2: weight concentration and drift of the set_change n_drop=1 anchor")
    print("=" * 90)
    res_sc, perf_sc, e_sc, ep_sc, bench, pool = rebacktest(sig, base, n_drop=1, rebalance="set_change")
    neff = weight_stats(res_sc.weights, "set_change n_drop=1")
    yrs = res_sc.weights.index.year
    for lo, hi, tag in ((2015, 2016, "first 2y (2015-16)"), (2022, 2023, "last  2y (2022-23)")):
        m = (yrs >= lo) & (yrs <= hi)
        weight_stats(res_sc.weights[m], tag)

    print("\n  same, for n_drop=5 (reference):")
    res5, perf5, e5, ep5, _, _ = rebacktest(sig, base, n_drop=5, rebalance="set_change")
    weight_stats(res5.weights, "set_change n_drop=5")

    print()
    print("=" * 90)
    print("TEST 3: control -- daily rebalance to equal weight (target_weights), same selection")
    print("=" * 90)
    rows = [dict(mode="set_change", n_drop=1, cost="real", ann=perf_sc.ann_return,
                 exc_hs300=e_sc["excess_ann_return"], exc_pool=ep_sc["excess_ann_return"],
                 ir_pool=ep_sc["information_ratio"], mdd=perf_sc.max_drawdown,
                 turn=perf_sc.avg_daily_turnover, cost_drag=perf_sc.total_cost_ratio, sharpe=perf_sc.sharpe)]
    for nd in (1, 5):
        for zero in (False, True):
            r, p, e, ep, _, _ = rebacktest(sig, base, n_drop=nd, rebalance="target_weights", zero_cost=zero)
            weight_stats(r.weights, f"target_weights n_drop={nd} cost={'zero' if zero else 'real'}")
            rows.append(dict(mode="target_weights", n_drop=nd, cost="zero" if zero else "real",
                             ann=p.ann_return, exc_hs300=e["excess_ann_return"],
                             exc_pool=ep["excess_ann_return"], ir_pool=ep["information_ratio"],
                             mdd=p.max_drawdown, turn=p.avg_daily_turnover,
                             cost_drag=p.total_cost_ratio, sharpe=p.sharpe))
            print(f"  -> target_weights n_drop={nd} cost={'zero' if zero else 'real'}: "
                  f"ann={p.ann_return*100:6.2f}% excPOOL={ep['excess_ann_return']*100:6.2f}% "
                  f"turn={p.avg_daily_turnover*100:5.2f}% mdd={p.max_drawdown*100:6.2f}%")

    df = pd.DataFrame(rows)
    out = CR.OUT_ROOT / "_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    df.to_json(out / "winner_run_diag.json", orient="records", indent=2)
    print("\n" + "=" * 90)
    print(df.to_string(index=False))
    print(f"\nVERDICT INPUT: set_change/excPOOL={ep_sc['excess_ann_return']*100:.2f}%  vs  "
          f"target_weights/cost_zero/excPOOL="
          f"{df.query('mode==\"target_weights\" and cost==\"zero\"')['exc_pool'].iloc[0]*100:.2f}%")
    print(f"saved -> {out/'winner_run_diag.json'}   total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

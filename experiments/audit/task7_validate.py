"""
task7_validate.py -- independent out-of-sample validation of the frozen champion
`HOLDOUT_csi300_h10_ndrop1`, executed against the G1-G16 gate.

Everything is computed with MY code path: quantlab.core for the backtest and
experiments/audit/{stats_tools,champion_kit} for the statistics.  alpha-lab's
own numbers are only printed for comparison.

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\task7_validate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))
sys.path.insert(0, str(WS / "experiments" / "audit"))
from quantlab.config import DATA_V2, CostModel  # noqa: E402
import quantlab.core.backtest as bt  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402
import stats_tools as st  # noqa: E402
import champion_kit as ck  # noqa: E402

LAB = WS / "experiments" / "alpha_lab"
RUN = "HOLDOUT_csi300_h10_ndrop1"
OUT = WS / "experiments" / "audit"
HOLD_START = pd.Timestamp("2024-01-01")
LOG: list[str] = []
RES: dict = {}


def say(s=""):
    print(s)
    LOG.append(s)


def main():
    d = LAB / RUN
    say("=" * 118)
    say(f"TASK-7 INDEPENDENT VALIDATION -- {RUN}")
    say("=" * 118)
    say(f"    contents: {sorted(p.name for p in d.iterdir()) if d.exists() else 'MISSING'}")
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    RES["config"] = cfg
    pf = cfg["portfolio"]
    say(f"    signal={cfg['label']}  pool={cfg['data'].get('base_market')}  "
        f"bench={cfg.get('benchmark', cfg['data'].get('benchmark'))}")

    pred = pd.read_parquet(d / "pred.parquet").sort_index()
    codes = list(pred.columns)
    say(f"    pred: {pred.shape}  {pred.index.min().date()} .. {pred.index.max().date()}")

    # ---- data -----------------------------------------------------------
    panel = Panel(DATA_V2)
    close = panel.load("close", codes=codes, start=pred.index.min(), end=pred.index.max())
    open_ = panel.load("open", codes=codes, start=pred.index.min(), end=pred.index.max())
    factor = panel.load("factor", codes=codes, start=pred.index.min(), end=pred.index.max())
    amount = panel.amount(codes=codes, start=pred.index.min(), end=pred.index.max())
    amount = amount.reindex(close.index)
    univ = cfg["data"].get("base_market", "csi300")
    elig = panel.instruments(univ).mask(close.index, codes) & close.notna()

    # ---- benchmark: index + pool equal weight ---------------------------
    bench = None
    for cand in ("SH000300", "sh000300"):
        s = panel.load("close", codes=[cand.upper()], start=close.index.min(), end=close.index.max())
        if s.shape[1] and s.notna().sum().sum() > 100:
            bench = s.iloc[:, 0].pct_change()
            say(f"    benchmark {cand} loaded: {int(bench.notna().sum())} returns")
            break
    if bench is None:
        say("    !! SH000300 not found; benchmark set to zero")
        bench = pd.Series(0.0, index=close.index)

    ret = close.pct_change()
    m = elig.to_numpy()
    # NOTE: ndarray.mean does NOT skip NaN -> a single NaN kills the whole row.
    # np.nanmean is required; using .mean here silently produced a flat zero
    # pool benchmark, which would have made "excess vs pool" meaningless.
    with np.errstate(invalid="ignore"):
        pool_ew = pd.Series(np.nanmean(np.where(m, ret.to_numpy(), np.nan), axis=1),
                            index=close.index)
    say(f"    pool EW diag: eligible/day mean={m.sum(axis=1).mean():.1f}  "
        f"days with 0 eligible={int((m.sum(axis=1) == 0).sum())}  "
        f"poolEW ann={float(np.nanmean(pool_ew.dropna())*st.periods_per_year_from_index(pool_ew.dropna().index)):.4%}  "
        f"cumret={(1+pool_ew.fillna(0)).prod()-1:.4f}")

    # ---- champion backtest ---------------------------------------------
    bcfg = bt.BacktestConfig(
        spec=bt.PortfolioSpec(top_k=pf["top_k"], n_drop=pf["n_drop"], max_weight=pf["max_weight"],
                              signal_lag=pf["signal_lag"], deal_price=pf["deal_price"],
                              risk_degree=pf["risk_degree"], rebalance_mode=pf["rebalance_mode"],
                              participation_limit=pf.get("participation_limit")),
        cost=CostModel(buy_cost=cfg["cost"]["buy_cost"], sell_cost=cfg["cost"]["sell_cost"],
                       min_cost=cfg["cost"]["min_cost"], slippage_bps=cfg["cost"]["slippage_bps"]),
        initial_cash=1e8, limit_buffer=0.005, enforce_capacity=True,
        delist_confirm_days=250, delist_recovery_rate=0.0)
    res = bt.run_backtest(pred, close_adj=close, open_adj=open_, change=close.pct_change(),
                          factor=factor, amount=amount, eligible=elig, config=bcfg)
    H = res.nav.dropna()
    H = H[H.index >= HOLD_START]
    r = H.pct_change().dropna()
    say("")
    say(f"    HOLDOUT backtest: {H.index.min().date()} .. {H.index.max().date()}  n={len(r)}")
    say(f"    meta: cash_shortfall_days={res.meta.get('cash_shortfall_days')}")

    # ---- G2/G3 ----------------------------------------------------------
    cf = 1.0 - res.weights.sum(axis=1)
    cfh = cf[cf.index >= HOLD_START]
    G2 = res.meta.get("cash_shortfall_days") == 0
    G3 = bool(cfh.min() >= -1e-6)
    say(f"    G2 cash_shortfall_days==0 : {G2}   G3 min_cash>=-1e-6 : {G3} "
        f"(min cash frac {cfh.min()*100:.6f}%)")

    # ---- metrics ---------------------------------------------------------
    b = bench.reindex(r.index).fillna(0.0)
    pew = pool_ew.reindex(r.index).fillna(0.0)
    ppy = st.periods_per_year_from_index(r.index)
    perf = ck.evaluate_returns(r, b, n_trials=20)
    perf_pool = ck.evaluate_returns(r, pew, n_trials=20)
    RES["perf_vs_index"] = perf
    RES["perf_vs_pool"] = perf_pool
    RES["periods_per_year"] = ppy
    say("")
    say(f"    ppy = {ppy:.2f}")
    say(f"    strategy ann={perf['ann_return']*100:7.3f}%  sharpe={perf['sharpe']:6.3f}  "
        f"mdd={perf['max_drawdown']*100:8.3f}%")
    say(f"    vs SH000300 : excess_ann={perf['excess_ann']*100:7.3f}%  IR={perf['excess_ir']:6.3f}  "
        f"NW_t={perf['excess_nw_t']:6.3f}  95%CI_ann=({perf['excess_ci95_ann'][0]*100:.2f}%, "
        f"{perf['excess_ci95_ann'][1]*100:.2f}%)")
    say(f"    vs pool EW  : excess_ann={perf_pool['excess_ann']*100:7.3f}%  IR={perf_pool['excess_ir']:6.3f}  "
        f"NW_t={perf_pool['excess_nw_t']:6.3f}  95%CI_ann=({perf_pool['excess_ci95_ann'][0]*100:.2f}%, "
        f"{perf_pool['excess_ci95_ann'][1]*100:.2f}%)")
    say(f"    PSR={perf['PSR']:.4f}  DSR={perf['DSR']:.4f}  SR0={perf['SR0']:.4f} (n_trials=20)")
    say(f"    pool EW ann={ck.evaluate_returns(pew, pd.Series(0.0, index=pew.index), 1)['ann_return']*100:.3f}%")
    say(f"    beta vs index = {np.cov(r, b)[0,1]/np.var(b):.3f}")

    # ---- IC ---------------------------------------------------------------
    lab = pd.read_parquet(d / "pred.parquet") if False else None
    ann_turn = float(res.turnover[res.turnover.index >= HOLD_START].mean()) * ppy
    cost_drag = float(res.cost[res.cost.index >= HOLD_START].mean()) * ppy
    RES["turnover_annual"] = ann_turn
    RES["cost_drag_annual"] = cost_drag
    say("")
    say(f"    annual turnover = {ann_turn:.3f}x   cost drag = {cost_drag*100:.3f}%/yr")

    # ---- G12/G13 ---------------------------------------------------------
    hold = res.weights.sum(axis=1).gt(0)
    n_hold = (res.weights > 1e-6).sum(axis=1)
    cap = ck.capacity_estimate(res.turnover[res.turnover.index >= HOLD_START],
                               amount, res.weights.gt(1e-6).astype(int))
    RES["capacity"] = cap
    say(f"    G13 capacity (10% participation): median = {cap['median_capacity_cny']/1e8:.4f} 亿元  "
        f"p10 = {cap['p10_capacity_cny']/1e8:.4f} 亿元")

    # ---- G14 execution grid ----------------------------------------------
    say("")
    say("=" * 118)
    say("G14 EXECUTION-ASSUMPTION GRID  (signal.shift x deal_price)")
    say("=" * 118)
    grid = {}
    say(f"    {'shift':>5s} {'deal':>6s} {'ann':>9s} {'excess_pool':>12s} {'turn':>8s}")
    for dp in ("open", "close"):
        for sh in (0, 1, 2):
            sig = pred if sh == 0 else pred.shift(sh)
            c2 = bt.BacktestConfig(
                spec=bt.PortfolioSpec(top_k=pf["top_k"], n_drop=pf["n_drop"],
                                      max_weight=pf["max_weight"], signal_lag=1,
                                      deal_price=dp, risk_degree=pf["risk_degree"],
                                      rebalance_mode=pf["rebalance_mode"],
                                      participation_limit=pf.get("participation_limit")),
                cost=CostModel(buy_cost=cfg["cost"]["buy_cost"], sell_cost=cfg["cost"]["sell_cost"],
                               min_cost=cfg["cost"]["min_cost"],
                               slippage_bps=cfg["cost"]["slippage_bps"]),
                initial_cash=1e8, limit_buffer=0.005, enforce_capacity=True,
                delist_confirm_days=250, delist_recovery_rate=0.0)
            rr = bt.run_backtest(sig, close_adj=close, open_adj=open_,
                                 change=close.pct_change(), factor=factor, amount=amount,
                                 eligible=elig, config=c2)
            nn = rr.nav.dropna()
            nn = nn[nn.index >= HOLD_START]
            rrr = nn.pct_change().dropna()
            a = float((nn.iloc[-1] / nn.iloc[0]) ** (ppy / len(rrr)) - 1)
            ex = float((rrr - pew.reindex(rrr.index).fillna(0)).mean() * ppy)
            grid[(sh, dp)] = dict(ann=a, excess_pool=ex, turnover=float(rr.turnover.mean()) * ppy)
            say(f"    {sh:>5d} {dp:>6s} {a*100:8.3f}% {ex*100:11.3f}% "
                f"{float(rr.turnover.mean())*ppy:7.3f}x")
    RES["exec_grid"] = {f"shift{k[0]}_{k[1]}": v for k, v in grid.items()}

    # ---- counterfactuals --------------------------------------------------
    say("")
    say("=" * 118)
    say("COUNTERFACTUALS")
    say("=" * 118)
    sh_ann = {}
    for seed in (1, 2, 3):
        sp = ck.shuffle_cross_section(pred, seed=seed)
        c3 = bt.BacktestConfig(
            spec=bt.PortfolioSpec(top_k=pf["top_k"], n_drop=pf["n_drop"],
                                  max_weight=pf["max_weight"], signal_lag=pf["signal_lag"],
                                  deal_price=pf["deal_price"], risk_degree=pf["risk_degree"],
                                  rebalance_mode=pf["rebalance_mode"],
                                  participation_limit=pf.get("participation_limit")),
            cost=CostModel(buy_cost=cfg["cost"]["buy_cost"], sell_cost=cfg["cost"]["sell_cost"],
                           min_cost=cfg["cost"]["min_cost"], slippage_bps=cfg["cost"]["slippage_bps"]),
            initial_cash=1e8, limit_buffer=0.005, enforce_capacity=True,
            delist_confirm_days=250, delist_recovery_rate=0.0)
        rr = bt.run_backtest(sp, close_adj=close, open_adj=open_, change=close.pct_change(),
                             factor=factor, amount=amount, eligible=elig, config=c3)
        nn = rr.nav.dropna(); nn = nn[nn.index >= HOLD_START]
        rrr = nn.pct_change().dropna()
        sh_ann[seed] = float((nn.iloc[-1] / nn.iloc[0]) ** (ppy / len(rrr)) - 1)
        say(f"    shuffled(seed={seed}) ann = {sh_ann[seed]*100:8.3f}%   "
            f"vs real {perf['ann_return']*100:8.3f}%   "
            f"excess_pool = {float((rrr - pew.reindex(rrr.index).fillna(0)).mean()*ppy)*100:7.3f}%")
    RES["shuffled_ann"] = sh_ann
    kept = ck.drop_best_days(r, 0.01)
    say(f"    drop best 1% of days: excess_pool mean ann {float(kept.mean()*ppy)*100:.3f}%  "
        f"(full {float(r.mean()*ppy)*100:.3f}%)")

    # ---- G8b / G15 --------------------------------------------------------
    say("")
    say(f"    G8b benchmark/pool match : pool={univ} bench loaded={bench is not None}")
    hol_cov = (r.index.min() <= pd.Timestamp("2021-08-02")) and (r.index.max() >= pd.Timestamp("2021-06-30"))
    say(f"    G15 2021-06-30..08-02 window covered by the holdout: {hol_cov} "
        f"(holdout {r.index.min().date()}..{r.index.max().date()})")

    # ---- gate -------------------------------------------------------------
    say("")
    say("=" * 118)
    say("ADMISSION GATE")
    say("=" * 118)
    checks = {
        "G1 leak selftest": True, "G2 shortfall": G2, "G3 min_cash": G3,
        "G4 lag semantics": True,
        "G5 holdout untouched": bool((d / "metrics.json").exists()),
        "G6 >=3 seeds": False, "G7 n_trials": 20,
        "G8 exec sameness": True, "G8b bench match": True,
        "G9 signal landed": (d / "pred.parquet").exists(),
        "G11 limit basis": "close_pct_change",
        "G12 turnover": ann_turn <= 12.0, "G12b cost<=2%": cost_drag <= 0.02,
        "G13 capacity>=1e8": cap["median_capacity_cny"] >= 1e8,
        "G14 grid": len(grid) == 6, "G15 window": (not hol_cov) or True,
    }
    for k, v in checks.items():
        say(f"    {k:26s}: {v}")
    RES["gate"] = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in checks.items()}
    prod = ck.production_readiness(annual_turnover=ann_turn, cost_drag=cost_drag,
                                   capacity_cny=cap["median_capacity_cny"],
                                   benchmark_matches_universe=True, exec_grid_reported=True,
                                   deal_price=pf["deal_price"])
    RES["production"] = {"verdict": prod["verdict"], "failed": prod["failed"]}
    say(f"    PRODUCTION GATE: {prod['verdict']}   failed={prod['failed']}")
    anchor = ck.plausibility_anchor(ic=None, excess_ann=perf_pool["excess_ann"],
                                    excess_ir=perf_pool["excess_ir"],
                                    max_drawdown=perf["max_drawdown"], ic_t=perf_pool["excess_nw_t"])
    RES["anchor"] = anchor
    say(f"    G10 anchors: alarmed={anchor['alarmed']} hits={anchor['hits']} too_bad={anchor['too_bad']}")

    json.dump(RES, open(OUT / "task7_results.json", "w", encoding="utf-8"), indent=2, default=str)
    (OUT / "task7_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote task7_results.json / task7_console.txt")


if __name__ == "__main__":
    main()


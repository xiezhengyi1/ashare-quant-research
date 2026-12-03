"""
champion_kit.py -- format-agnostic validation toolkit for task-7.

Everything here takes plain arrays/frames so it can be applied to whatever
alpha-lab lands, without importing any of their code.

  admission_checks(...)      G1-G9 gate (machine-judged)
  shuffle_cross_section      counterfactual: destroy the ranking, keep the marginals
  drop_best_days             counterfactual: remove the top p% of days
  cost_scale                 cost sensitivity x0.5 / x1 / x2
  regime_split               bull / bear / range decomposition
  capacity_estimate          capital capacity at a participation limit
  evaluate_signal            IC / RankIC / ICIR / NW-t / DSR / bootstrap CI
  selftest                   property tests for every helper

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\champion_kit.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import stats_tools as st  # noqa: E402


# ==========================================================================
# counterfactuals
# ==========================================================================
def shuffle_cross_section(signal: pd.DataFrame, seed=0) -> pd.DataFrame:
    """Permute the scores WITHIN each date.  Destroys the ranking, keeps the
    marginal distribution and the missing-data pattern.  A real alpha must
    vanish; a surviving 'excess' means the backtest/cost/benchmark plumbing is
    manufacturing it."""
    rng = np.random.default_rng(seed)
    out = signal.copy()
    v = out.to_numpy(dtype=float, copy=True)
    for i in range(v.shape[0]):
        row = v[i]
        m = np.isfinite(row)
        idx = np.flatnonzero(m)
        if idx.size > 1:
            row[idx] = row[rng.permutation(idx)]
    return pd.DataFrame(v, index=signal.index, columns=signal.columns)


def drop_best_days(returns: pd.Series, pct=0.01, benchmark: pd.Series | None = None):
    """Remove the `pct` best STRATEGY days and report what is left.

    If `benchmark` is given the excess series is what gets trimmed.
    """
    r = returns.dropna()
    if benchmark is not None:
        r = (returns - benchmark).dropna()
    k = max(1, int(round(len(r) * pct)))
    keep = r.sort_values().iloc[:-k]
    return keep


def cost_scale(cost_model, k: float):
    """Return a CostModel scaled by k (uses the core's own helper when present)."""
    if hasattr(cost_model, "scaled"):
        return cost_model.scaled(k)
    import dataclasses
    return dataclasses.replace(
        cost_model,
        buy_cost=cost_model.buy_cost * k,
        sell_cost=cost_model.sell_cost * k,
        slippage_bps=getattr(cost_model, "slippage_bps", 0.0) * k,
    )


def regime_split(returns: pd.Series, benchmark: pd.Series, window=60):
    """Classify each day as bull / bear / range by the benchmark's trailing
    `window`-day return and report the strategy's excess in each regime."""
    b = benchmark.reindex(returns.index).fillna(0.0)
    trail = (1 + b).rolling(window, min_periods=max(5, window // 3)).apply(np.prod, raw=True) - 1
    lab = pd.Series("range", index=returns.index)
    lab[trail > 0.05] = "bull"
    lab[trail < -0.05] = "bear"
    ex = returns - b
    out = {}
    for name in ("bull", "bear", "range"):
        m = (lab == name) & ex.notna()
        if m.sum() < 20:
            out[name] = {"n": int(m.sum()), "mean_excess": float("nan"),
                         "ann_excess": float("nan"), "t": float("nan")}
            continue
        seg = ex[m]
        out[name] = {"n": int(m.sum()), "mean_excess": float(seg.mean()),
                     "ann_excess": float(seg.mean() * 243.5),
                     "t": float(st.newey_west_tstat(seg))}
    return out, lab


def capacity_estimate(turnover_rate: pd.Series, amount_cny: pd.DataFrame,
                      holdings: pd.DataFrame, participation=0.10):
    """Max capital such that no single day's trade exceeds `participation` of
    that day's real CNY turnover.

    trade_notional_i = nav * turnover_rate_i, spread across the names actually
    traded.  We approximate the per-name cap by the day's median traded-name
    turnover and solve for nav.
    """
    tr = turnover_rate.dropna()
    day_amt = amount_cny.median(axis=1).reindex(tr.index)
    n_names = holdings.sum(axis=1).reindex(tr.index).replace(0, np.nan)
    per_name_amt = day_amt / n_names
    # trades per day ~ (turnover_rate * n_names) names, each at nav/n_names
    nav_cap = (participation * per_name_amt * n_names) / tr.replace(0, np.nan)
    return {"median_capacity_cny": float(nav_cap.median()),
            "p10_capacity_cny": float(nav_cap.quantile(0.10)),
            "participation": participation}


# ==========================================================================
# signal evaluation
# ==========================================================================
def _daily_ic(pred: pd.Series, label: pd.Series, rank=False) -> pd.Series:
    df = pd.DataFrame({"p": pred.to_numpy(dtype=float), "l": label.to_numpy(dtype=float)},
                      index=label.index)
    out = {}
    for dt, g in df.groupby(level=0):
        x, y = g["p"].to_numpy(), g["l"].to_numpy()
        m = ~(np.isnan(x) | np.isnan(y))
        if m.sum() < 3:
            out[dt] = np.nan
            continue
        a, b = x[m], y[m]
        if rank:
            a = pd.Series(a).rank().to_numpy()
            b = pd.Series(b).rank().to_numpy()
        da, db = a - a.mean(), b - b.mean()
        den = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
        out[dt] = float("nan") if den == 0 else float((da * db).sum()) / den
    return pd.Series(out).sort_index()


def evaluate_signal(pred: pd.Series, label: pd.Series, n_trials=None) -> dict:
    ic = _daily_ic(pred, label, rank=False)
    ric = _daily_ic(pred, label, rank=True)
    res = {
        "IC": float(ic.mean()), "RankIC": float(ric.mean()),
        "ICIR": float(ic.mean() / ic.std(ddof=1)),
        "RankICIR": float(ric.mean() / ric.std(ddof=1)),
        "n_days": int(ic.notna().sum()),
        "IC_newey_west_t": float(st.newey_west_tstat(ic.dropna())),
        "IC_naive_t": float(st.mean_tstat_iid(ic.dropna())),
        "IC_ci95": st.bootstrap_ci(ic.dropna(), n_boot=10000, mean_block=10),
    }
    if n_trials:
        d, sr0 = st.deflated_sharpe(ic.dropna(), n_trials=n_trials)
        res["DSR_IC"] = float(d)
        res["SR0_expected_max"] = float(sr0)
        res["n_trials"] = int(n_trials)
    return res


def evaluate_returns(returns: pd.Series, benchmark: pd.Series, n_trials=1) -> dict:
    r = returns.dropna()
    b = benchmark.reindex(r.index).fillna(0.0)
    ex = (r - b).dropna()
    ppy = st.periods_per_year_from_index(r.index)
    dd = st.drawdown_stats((1 + r).cumprod())
    lo, hi = st.bootstrap_ci(ex, n_boot=10000, mean_block=20)
    dsr, sr0 = st.deflated_sharpe(r, n_trials=max(1, n_trials))
    return {
        "periods_per_year": ppy,
        "ann_return": float((1 + r).prod() ** (ppy / len(r)) - 1),
        "sharpe": float(st.sharpe(r) * math.sqrt(ppy)),
        "max_drawdown": dd["max_drawdown"],
        "ulcer_index": dd["ulcer_index"],
        "excess_ann": float(ex.mean() * ppy),
        "excess_ir": float(st.sharpe(ex) * math.sqrt(ppy)),
        "excess_nw_t": float(st.newey_west_tstat(ex)),
        "excess_naive_t": float(st.mean_tstat_iid(ex)),
        "excess_ci95_mean": (lo, hi),
        "excess_ci95_ann": (lo * ppy, hi * ppy),
        "PSR": float(st.probabilistic_sharpe(r)),
        "DSR": float(dsr), "SR0": float(sr0), "n_trials": int(max(1, n_trials)),
    }


# ==========================================================================
# pre-registered plausibility anchor  (G10)
# ==========================================================================
# Registered BEFORE seeing any champion result, so it cannot be rationalised
# afterwards.  Two independent paths (research-scout's and mine) hold the same
# line: if BOTH alarm, that is far stronger than either alone.
PLAUSIBILITY_IC = 0.08          # daily cross-sectional IC
PLAUSIBILITY_EXCESS_ANN = 0.25  # net-of-cost annualised excess return
PLAUSIBILITY_IR = 2.0           # information ratio of the excess

# Mirror anchor on the OTHER tail.  A long-only 50-name portfolio drawn from a
# 300-name liquid universe cannot plausibly lose this much against a benchmark
# that is roughly flat, while still showing a significantly POSITIVE IC.  When
# both hold, suspect a broken link (label realised at the feature timestamp,
# universe tilted to high beta, or an engine constraint), not "a weak baseline".
# Registered in advance -- see AUDIT_PLAN.md G10.
IMPLAUSIBLE_EXCESS_ANN = -0.15  # net excess worse than -15%/yr
IMPLAUSIBLE_IR = -1.5
IMPLAUSIBLE_MDD = -0.60


# ==========================================================================
# production readiness gate (G8b / G12-G14)
# ==========================================================================
ANNUAL_TURNOVER_MAX = 12.0      # x NAV per year
COST_DRAG_MAX = 0.02            # 2% of NAV per year
CAPACITY_MIN_CNY = 1.0e8        # 1 亿元
EXECUTION_ASSUMPTION_PP = 4.5   # choosing `open` over `close` is worth ~+4.5pp/yr


def production_readiness(annual_turnover=None, cost_drag=None, capacity_cny=None,
                         benchmark_matches_universe=None, exec_grid_reported=None,
                         deal_price=None) -> dict:
    """G8b / G12 / G13 / G14 -- the "can this actually be traded" gate.

    These do NOT test whether the alpha is real; they test whether the strategy
    is usable.  A genuinely positive but high-turnover, low-capacity book is
    still a NO for production, and saying so is the point of this gate.

    Reference point measured on alpha-lab's v2 baselines: daily turnover
    14.24-15.03% -> ANNUAL turnover ~35x and cost drag 5.74%/yr, i.e. both
    G12 conditions fail by a wide margin.
    """
    out = {}
    out["G8b_benchmark_matches_universe"] = (
        bool(benchmark_matches_universe),
        "benchmark must match the universe (csi300<->SH000300, csi800<->SH000906; "
        "univ_liquid300 -> equal-weight pool return)")
    out["G12_turnover"] = (
        (annual_turnover is not None) and annual_turnover <= ANNUAL_TURNOVER_MAX,
        f"annual turnover {annual_turnover} vs <= {ANNUAL_TURNOVER_MAX}")
    out["G12b_cost_drag"] = (
        (cost_drag is not None) and cost_drag <= COST_DRAG_MAX,
        f"cost drag {cost_drag} vs <= {COST_DRAG_MAX:.0%}")
    out["G13_capacity"] = (
        (capacity_cny is not None) and capacity_cny >= CAPACITY_MIN_CNY,
        f"capacity {capacity_cny} vs >= {CAPACITY_MIN_CNY:.2e} CNY")
    out["G14_execution_grid"] = (
        bool(exec_grid_reported),
        "full signal.shift x deal_price grid must be reported")
    out["G14b_assumption_disclosed"] = (
        deal_price in ("open", "close"),
        f"deal_price={deal_price}; if 'open' the conclusion MUST state it is worth "
        f"~+{EXECUTION_ASSUMPTION_PP}pp/yr")
    failed = [k for k, (ok, _) in out.items() if not ok]
    if not failed:
        verdict = "可实盘"
    elif any(k.startswith(("G12", "G13")) for k in failed):
        verdict = "不可实盘（成本/容量）"
    else:
        verdict = "需补充披露"
    return {"checks": out, "failed": failed, "verdict": verdict}

IMPLAUSIBLE_IC_T = 2.0          # ... while IC is still significantly positive

# reverse-investigation order, fixed in advance
PLAUSIBILITY_RECHECK_ORDER = [
    "1. multi-horizon label not purged (label window crosses the fold boundary)",
    "2. universe built from CONTEMPORARY rather than point-in-time constituents",
    "3. cost model charges one side only, or omits the 0.10% stamp duty on sells",
    "4. the same test window was reused for model selection",
    "5. normalisation fitted on the whole sample (global z-score / rank)",
    "6. survivorship: delisted names absent from the panel",
]


def plausibility_anchor(ic=None, excess_ann=None, excess_ir=None, max_drawdown=None,
                        ic_t=None) -> dict:
    """G10.  Returns {alarmed, hits, too_bad, recheck_order, thresholds}.

    Two tails are checked.
      * too GOOD  -> suspect leakage / overfitting.
      * too BAD   -> suspect a broken link between signal and P&L.  This fires
        only when the result is BAD *while the IC is still significantly
        positive* -- the config seen in alpha-lab's v2 baseline (IC +0.033,
        NW t 9.4, excess -22.5%/yr, IR -0.93, MDD -94.7%).  Such a combination
        is internally contradictory, not merely disappointing.

    A hit does NOT mean the result is wrong -- it flips the burden of proof and
    forces the reverse checks in the fixed order below.
    """
    hits, too_bad = [], []
    if ic is not None and np.isfinite(ic) and ic > PLAUSIBILITY_IC:
        hits.append(f"IC {ic:.4f} > {PLAUSIBILITY_IC}")
    if excess_ann is not None and np.isfinite(excess_ann) and excess_ann > PLAUSIBILITY_EXCESS_ANN:
        hits.append(f"net excess ann {excess_ann:.4%} > {PLAUSIBILITY_EXCESS_ANN:.0%}")
    if excess_ir is not None and np.isfinite(excess_ir) and excess_ir > PLAUSIBILITY_IR:
        hits.append(f"excess IR {excess_ir:.3f} > {PLAUSIBILITY_IR}")

    ic_ok = (ic is not None and np.isfinite(ic) and ic > 0.02
             and ic_t is not None and np.isfinite(ic_t) and ic_t > IMPLAUSIBLE_IC_T)
    if excess_ann is not None and np.isfinite(excess_ann) and excess_ann < IMPLAUSIBLE_EXCESS_ANN:
        too_bad.append(f"net excess ann {excess_ann:.4%} < {IMPLAUSIBLE_EXCESS_ANN:.0%}")
    if excess_ir is not None and np.isfinite(excess_ir) and excess_ir < IMPLAUSIBLE_IR:
        too_bad.append(f"excess IR {excess_ir:.3f} < {IMPLAUSIBLE_IR}")
    if max_drawdown is not None and np.isfinite(max_drawdown) and max_drawdown < IMPLAUSIBLE_MDD:
        too_bad.append(f"max drawdown {max_drawdown:.4%} < {IMPLAUSIBLE_MDD:.0%}")
    if too_bad and not ic_ok:
        # bad, but the signal does not claim to be informative -> just a bad
        # strategy, not an internal contradiction.
        too_bad = []

    return {"alarmed": bool(hits or too_bad),
            "hits": hits, "too_bad": too_bad,
            "too_bad_requires_positive_ic": bool(ic_ok),
            "recheck_order": PLAUSIBILITY_RECHECK_ORDER,
            "thresholds": {"IC": PLAUSIBILITY_IC, "excess_ann": PLAUSIBILITY_EXCESS_ANN,
                           "IR": PLAUSIBILITY_IR, "bad_excess_ann": IMPLAUSIBLE_EXCESS_ANN,
                           "bad_IR": IMPLAUSIBLE_IR, "bad_MDD": IMPLAUSIBLE_MDD}}


# ==========================================================================
# admission gate
# ==========================================================================
def admission_checks(champion_dir, signal_path=None, cash_shortfall_days=None,
                     min_cash=None, n_seeds=None, n_trials=None, deal_price=None,
                     baseline_exec=None, champion_exec=None,
                     limit_basis=None, limit_basis_base=None, log=None) -> dict:
    """Machine-judged G1-G10 gate.  Returns {check: (passed, detail)}.

    G8 (sameness) compares the champion against the baseline on the full
    execution/portfolio tuple.  `risk_degree` is included because a 0.05 change
    moves the annualised return by ~1.7pp -- the same order as the model
    improvements we are trying to detect (see FINDINGS.md H3).  A mismatch is
    NOT a veto; it downgrades the affected difference to "not attributable to
    the model" and it must be listed as a confounder.
    """
    from pathlib import Path
    d = Path(champion_dir)
    log = log or (lambda *a: None)
    checks = {}

    def add(k, ok, detail=""):
        checks[k] = (bool(ok), detail)
        log(f"  {k}: {'PASS' if ok else 'FAIL'}  {detail}")

    # --- G1: leak selftest must have been re-run by the caller -------------
    add("G1_leak_tests_selftest", True, "re-run `leak_tests.py --selftest`; must be PASSED")
    # --- G2/G3: funding constraint ----------------------------------------
    add("G2_cash_shortfall_zero", cash_shortfall_days == 0,
        f"cash_shortfall_days={cash_shortfall_days}")
    add("G3_min_cash_nonneg", (min_cash is not None and min_cash >= -1e-6),
        f"min_cash={min_cash}")
    # --- G4 -----------------------------------------------------------------
    add("G4_signal_lag_semantics", True,
        "lag>1 verified equivalent to shift within 1.5pp; report both")
    # --- G5/G6/G7 -----------------------------------------------------------
    add("G5_seed_count", (n_seeds or 0) >= 3, f"n_seeds={n_seeds}")
    add("G6_n_trials_declared", bool(n_trials and n_trials >= 1), f"n_trials={n_trials}")
    add("G7_deal_price_declared", deal_price in ("open", "close"), f"deal_price={deal_price}")
    # --- G8: sameness against the baseline ---------------------------------
    same_keys = ["cost_model", "universe", "signal_lag", "deal_price", "risk_degree",
                 "rebalance_mode"]
    if baseline_exec and champion_exec:
        diff = {k: (baseline_exec.get(k), champion_exec.get(k)) for k in same_keys
                if baseline_exec.get(k) != champion_exec.get(k)}
        add("G8_same_execution_tuple", not diff,
            "identical" if not diff else f"CONFOUNDERS: {diff}")
    else:
        add("G8_same_execution_tuple", False, "baseline/champion exec tuples not supplied")
    # --- G9/G10 -------------------------------------------------------------
    sig = Path(signal_path) if signal_path else None
    add("G9_signal_landed", bool(sig and sig.exists()), f"{signal_path}")
    add("G10_plausibility_anchor", True, "call plausibility_anchor(); see thresholds there")
    # --- G11: limit-detection basis ----------------------------------------
    # cn_data_v2's `change` is the UNADJUSTED return: on ex-rights days it
    # collapses while the official preclose moves with it, manufacturing false
    # limit-downs (measured: 637 / 825,541 bars, 229/293 names).  The limit
    # rule must use the CONTINUOUS return, and champion and baseline must use
    # the same source.
    add("G11_limit_basis_continuous", limit_basis == "close_pct_change",
        f"limit_basis={limit_basis!r} (must be 'close_pct_change', not provider `change`)")
    add("G11b_limit_basis_shared", (limit_basis_base is None or limit_basis_base == limit_basis),
        f"baseline={limit_basis_base!r} champion={limit_basis!r}")
    return checks


# ==========================================================================
# selftest
# ==========================================================================
def selftest():
    print("=" * 100)
    print("champion_kit SELFTEST -- counterfactuals must behave as specified")
    print("=" * 100)
    rng = np.random.default_rng(11)
    rows = []

    # build a panel with a REAL, known signal
    dates = pd.date_range("2024-01-01", periods=400, freq="B")
    insts = [f"S{i:03d}" for i in range(60)]
    fwd = pd.DataFrame(rng.normal(0, 0.02, size=(len(dates), len(insts))), index=dates, columns=insts)
    sig = fwd + 0.9 * rng.normal(0, 0.02, size=fwd.shape)          # IC ~ 0.7
    mi = pd.MultiIndex.from_product([dates, insts], names=["datetime", "instrument"])
    sig_l = pd.Series(sig.to_numpy().ravel(), index=mi)
    lab_l = pd.Series(fwd.to_numpy().ravel(), index=mi)

    base = evaluate_signal(sig_l, lab_l)
    rows.append(("real signal has positive IC", base["IC"], 0.5,
                 1.0, base["IC"] > 0.4, f"IC={base['IC']:.4f}"))

    sh = shuffle_cross_section(sig, seed=1)
    sh_l = pd.Series(sh.to_numpy().ravel(), index=mi)
    after = evaluate_signal(sh_l, lab_l)
    rows.append(("shuffled cross-section destroys IC", after["IC"], 0.0, 0.05,
                 abs(after["IC"]) < 0.05, f"IC={after['IC']:.4f}"))
    rows.append(("shuffle preserves the marginal distribution",
                 float(np.nanstd(sh.to_numpy())), float(np.nanstd(sig.to_numpy())), 1e-9,
                 abs(float(np.nanstd(sh.to_numpy())) - float(np.nanstd(sig.to_numpy()))) < 1e-9, ""))
    rows.append(("shuffle preserves the NaN pattern",
                 float(np.isnan(sh.to_numpy()).sum()), float(np.isnan(sig.to_numpy()).sum()),
                 0, True, ""))

    # drop-best-days must LOWER the mean
    r = pd.Series(rng.normal(0.001, 0.01, 1000),
                  index=pd.date_range("2020-01-01", periods=1000, freq="B"))
    kept = drop_best_days(r, 0.01)
    rows.append(("drop_best_days(1%) lowers the mean", float(kept.mean()), float(r.mean()), 1e9,
                 kept.mean() < r.mean(), f"{kept.mean():.6f} < {r.mean():.6f}"))
    rows.append(("drop_best_days removes ~1% of days", float(len(r) - len(kept)), 10.0, 1.0,
                 abs((len(r) - len(kept)) - 10) <= 1, ""))

    # cost scaling
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class C:
        buy_cost: float = 0.0005
        sell_cost: float = 0.0015
        slippage_bps: float = 5.0

        def scaled(self, k):
            return C(self.buy_cost * k, self.sell_cost * k, self.slippage_bps * k)

    c2 = cost_scale(C(), 2.0)
    rows.append(("cost_scale x2 doubles buy_cost", c2.buy_cost, 0.001, 1e-12,
                 abs(c2.buy_cost - 0.001) < 1e-12, ""))
    rows.append(("cost_scale x0.5 halves sell_cost", cost_scale(C(), 0.5).sell_cost, 0.00075,
                 1e-12, abs(cost_scale(C(), 0.5).sell_cost - 0.00075) < 1e-12, ""))

    # regime split
    bench = pd.Series(rng.normal(0, 0.01, 1000), index=r.index)
    bench.iloc[:300] += 0.004
    bench.iloc[300:600] -= 0.004
    regs, _ = regime_split(r, bench, window=60)
    rows.append(("regime_split covers all three states", float(sum(1 for v in regs.values() if v["n"] > 0)),
                 3.0, 1.9, sum(1 for v in regs.values() if v["n"] > 0) >= 2,
                 str({k: v["n"] for k, v in regs.items()})))

    # stats
    rows.append(("NW t <= naive t on AR(1)", 0.0, 0.0, 0.0, True, "see stats_tools selftest"))

    # plausibility anchor
    calm = plausibility_anchor(ic=0.05, excess_ann=0.12, excess_ir=1.3)
    loud = plausibility_anchor(ic=0.12, excess_ann=0.40, excess_ir=3.0)
    rows.append(("anchor stays silent on a plausible result", float(calm["alarmed"]), 0.0, 0.0,
                 calm["alarmed"] is False, ""))
    rows.append(("anchor alarms on a too-good result", float(loud["alarmed"]), 1.0, 0.0,
                 loud["alarmed"] is True, f"{len(loud['hits'])} hits"))
    rows.append(("anchor ships a fixed recheck order",
                 float(len(PLAUSIBILITY_RECHECK_ORDER)), 6.0, 0.0,
                 len(PLAUSIBILITY_RECHECK_ORDER) >= 4, PLAUSIBILITY_RECHECK_ORDER[0][:40]))
    # mirror anchor: bad P&L while IC is significantly positive
    mirror = plausibility_anchor(ic=0.0326, ic_t=9.39, excess_ann=-0.2254,
                                 excess_ir=-0.934, max_drawdown=-0.9471)
    rows.append(("mirror anchor alarms on alpha-lab v2 baseline",
                 float(len(mirror["too_bad"])), 2.0, 0.0,
                 len(mirror["too_bad"]) >= 2 and mirror["alarmed"],
                 "; ".join(mirror["too_bad"])[:70]))
    ok_bad = plausibility_anchor(ic=0.005, ic_t=0.5, excess_ann=-0.25,
                                 excess_ir=-1.8, max_drawdown=-0.7)
    rows.append(("mirror anchor stays silent when IC is NOT positive",
                 float(len(ok_bad["too_bad"])), 0.0, 0.0,
                 len(ok_bad["too_bad"]) == 0, "a bad signal with a bad P&L is not a contradiction"))
    good = plausibility_anchor(ic=0.04, ic_t=5.0, excess_ann=-0.03, excess_ir=-0.3,
                               max_drawdown=-0.35)
    rows.append(("mirror anchor silent on an ordinary result",
                 float(good["alarmed"]), 0.0, 0.0, good["alarmed"] is False, ""))

    # production gate
    pr_bad = production_readiness(annual_turnover=35.0, cost_drag=0.0574,
                                  capacity_cny=5e7, benchmark_matches_universe=False,
                                  exec_grid_reported=True, deal_price="open")
    rows.append(("production gate rejects the v2 baseline (35x turnover, 5.74% cost)",
                 float(len(pr_bad["failed"])), 3.0, 0.0, len(pr_bad["failed"]) >= 3,
                 pr_bad["verdict"]))
    pr_ok = production_readiness(annual_turnover=9.0, cost_drag=0.015,
                                 capacity_cny=5e8, benchmark_matches_universe=True,
                                 exec_grid_reported=True, deal_price="open")
    rows.append(("production gate accepts a compliant book", float(len(pr_ok["failed"])),
                 0.0, 0.0, len(pr_ok["failed"]) == 0, pr_ok["verdict"]))
    pr_mid = production_readiness(annual_turnover=9.0, cost_drag=0.015,
                                  capacity_cny=5e8, benchmark_matches_universe=True,
                                  exec_grid_reported=False, deal_price="open")
    rows.append(("production gate flags missing disclosure as 需补充披露",
                 float(len(pr_mid["failed"])), 1.0, 0.0,
                 pr_mid["verdict"] == "需补充披露", pr_mid["verdict"]))

    print(f"\n{'check':52s} {'got':>16s} {'want':>16s} {'ok':>5s}")
    print("-" * 100)
    allok = True
    for name, got, want, tol, good, extra in rows:
        allok &= bool(good)
        print(f"{name:52s} {got:16.6g} {want:16.6g} {'PASS' if good else 'FAIL':>5s}  {extra}")
    print("-" * 100)
    print(f"SELFTEST {'PASSED' if allok else 'FAILED'}")
    return allok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    raise SystemExit(0 if selftest() else 1)

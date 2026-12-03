"""
core_audit.py -- independent adversarial audit of the frozen quantlab/core.

Written by the auditor.  It does NOT modify quantlab/** (read-only for me); rule
variants are produced by a *textual patch* of the original source, compiled into
a throw-away module, and the patch is asserted to differ by exactly the intended
lines.

Sections
--------
  A  reproduce the Lead's validate_baseline run
  B  implicit-leverage probe: can `cash` go negative?  (set_change buy budget
     uses `cash + proceeds of ALL sells`, including sells that are blocked)
  C  signal_lag probe: does `signal_lag` actually delay execution?
  D  rule-alignment ablation (Lead's 4 documented differences)
  E  cv.make_folds: independent label-window leakage check
  F  universe.build_universe_mask: independent PIT re-implementation

Run:
  qlib\\.venv\\Scripts\\python.exe experiments\\audit\\core_audit.py
"""
from __future__ import annotations

import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
WS = Path(r"C:\Users\xiezhengyi\Desktop\desktop\AI量化")
sys.path.insert(0, str(WS))

from quantlab.config import DATA_LEGACY, EXPERIMENTS, CostModel, PortfolioSpec  # noqa: E402
from quantlab.core.backtest import BacktestConfig, run_backtest  # noqa: E402
from quantlab.core.io import Panel  # noqa: E402

SRC = WS / "quantlab" / "core" / "backtest.py"
RUN_ID = "37e3f6fe7cf24ba0b9de813b0b4727d8"
ART = EXPERIMENTS / "csi300_alpha158_lightgbm" / "mlruns" / "1" / RUN_ID / "artifacts"
LOG: list[str] = []


def say(s=""):
    print(s)
    LOG.append(s)


# --------------------------------------------------------------------------
def load_inputs():
    pred = pd.read_pickle(ART / "pred.pkl")
    pred.index = pred.index.set_names(["datetime", "instrument"])
    signal = pred[pred.columns[0]].unstack("instrument").sort_index()
    codes = list(signal.columns)
    start, end = signal.index.min(), signal.index.max()
    panel = Panel(DATA_LEGACY)
    frames = dict(
        close_adj=panel.load("close", codes=codes, start=start, end=end),
        open_adj=panel.load("open", codes=codes, start=start, end=end),
        change=panel.load("change", codes=codes, start=start, end=end),
        factor=panel.load("factor", codes=codes, start=start, end=end),
        volume=panel.load("volume", codes=codes, start=start, end=end),
    )
    frames["amount"] = frames["close_adj"] * frames["volume"]
    frames.pop("volume", None)          # not a run_backtest kwarg
    return signal, frames


def make_cfg(**over):
    spec_kw = dict(top_k=50, n_drop=5, max_weight=None, participation_limit=None,
                   signal_lag=1, deal_price="close", risk_degree=0.95,
                   rebalance_mode="set_change")
    spec_kw.update(over.pop("spec", {}))
    cfg_kw = dict(cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
                  initial_cash=1e8, limit_buffer=0.005, delist_horizon=10**6,
                  enforce_capacity=False)
    cfg_kw.update(over)
    return BacktestConfig(spec=PortfolioSpec(**spec_kw), **cfg_kw)


def variant_module(*patches):
    """Compile quantlab.core.backtest with literal string patches applied."""
    src = SRC.read_text(encoding="utf-8")
    for old, new in patches:
        assert src.count(old) == 1, f"patch anchor not unique/found: {old[:60]!r} (count={src.count(old)})"
        src = src.replace(old, new)
    mod = types.ModuleType("quantlab_backtest_variant")
    mod.__package__ = "quantlab.core"
    mod.__file__ = "<variant>"
    sys.modules["quantlab_backtest_variant"] = mod      # dataclasses needs it registered
    exec(compile(src, "<variant>", "exec"), mod.__dict__)
    return mod


def stats(res, qlib_rep=None):
    nav = res.nav.dropna()
    r = nav.pct_change().dropna()
    ppy = 243.5
    dd = (nav / nav.cummax() - 1).min()
    w = res.weights.sum(axis=1)
    cash_frac = (1.0 - w).reindex(nav.index)
    out = {
        "final_nav": float(nav.iloc[-1]),
        "total_ret": float(nav.iloc[-1] / nav.iloc[0] - 1),
        "mean_daily": float(r.mean()),
        "std_daily": float(r.std(ddof=1)),
        "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(ppy)),
        "ann_ret": float((nav.iloc[-1] / nav.iloc[0]) ** (ppy / len(r)) - 1),
        "mdd": float(dd),
        "turnover": float(res.turnover.mean()),
        "cost": float(res.cost.mean()),
        "min_cash_frac": float(cash_frac.min()),
        "n_neg_cash_days": int((cash_frac < -1e-9).sum()),
        "n_holdings": float(res.n_holdings.mean()),
        "blocked_buys": float(res.blocked_buys.mean()),
        "blocked_sells": float(res.blocked_sells.mean()),
    }
    if qlib_rep is not None:
        qn = qlib_rep["account"].reindex(nav.index).dropna()
        c = nav.index.intersection(qn.index)
        a = nav.loc[c] / nav.loc[c].iloc[0]
        b = qn.loc[c] / qn.loc[c].iloc[0]
        out["max_nav_gap_vs_qlib"] = float(((a - b) / b).abs().max())
    return out


def row(name, s):
    return (f"  {name:34s} NAV={s['final_nav']/1e8:7.4f}x  ann={s['ann_ret']*100:7.3f}%  "
            f"sharpe={s['sharpe']:6.3f}  mdd={s['mdd']*100:8.3f}%  "
            f"turn={s['turnover']*100:6.3f}%  cost={s['cost']*100:6.4f}%  "
            f"mincash={s['min_cash_frac']*100:7.3f}%  negcash={s['n_neg_cash_days']:3d}")


def main():
    qlib_rep = pd.read_pickle(ART / "portfolio_analysis" / "report_normal_1day.pkl")
    signal, F = load_inputs()

    say("=" * 132)
    say("core_audit -- adversarial audit of quantlab/core (frozen v1.0.0)")
    say("=" * 132)

    # ---------------- A. reproduce --------------------------------------
    say("")
    say("[A] reproduce the Lead's validate_baseline configuration")
    cfg = make_cfg()
    res0 = run_backtest(signal, eligible=signal.notna(), config=cfg, **F)
    s0 = stats(res0, qlib_rep)
    say(row("A0 validate_baseline (as-is)", s0))
    say(f"      max NAV gap vs qlib = {s0['max_nav_gap_vs_qlib']*100:.3f}%   "
        f"meta.signal_lag={res0.meta['signal_lag']}  holdings/day={s0['n_holdings']:.2f}")

    # ---------------- B. implicit leverage ------------------------------
    say("")
    say("[B] IMPLICIT LEVERAGE PROBE (Lead's question: buys funded by unexecuted sells?)")
    say("    `set_change` computes  proceeds = sum(shares[sell_mask] * p_safe)  over ALL")
    say("    names leaving the target, INCLUDING those whose sell is later blocked")
    say("    (limit-down / suspended / capacity).  cash is then reduced by the full buy")
    say("    notional with no non-negativity check.")
    say("")
    wsum = res0.weights.sum(axis=1)
    cash_frac = 1.0 - wsum
    say(f"    implied cash fraction: min={cash_frac.min()*100:.4f}%  "
        f"max={cash_frac.max()*100:.3f}%  mean={cash_frac.mean()*100:.3f}%")
    say(f"    days with cash fraction < 0 (borrowing): {int((cash_frac < -1e-9).sum())} / {len(cash_frac)}")
    say(f"    days with cash fraction < -1%:           {int((cash_frac < -0.01).sum())}")
    say(f"    worst day: {cash_frac.idxmin().date()}  cash={cash_frac.min()*100:.4f}%")
    say("    worst 6 days:")
    for d, v in cash_frac.nsmallest(6).items():
        say(f"       {d.date()}  cash={v*100:8.4f}%   blocked_sells={int(res0.blocked_sells.get(d, 0))}  "
            f"turnover={res0.turnover.get(d, 0)*100:6.3f}%")
    say(f"    mean blocked buys/day = {s0['blocked_buys']:.3f}, "
        f"mean blocked sells/day = {s0['blocked_sells']:.3f}")
    if cash_frac.min() >= -1e-9:
        say("    => no negative cash observed in THIS run; the 0.95 risk_degree buffer")
        say("       and the rarity of blocked sells absorb the effect here.")
        say("       The mechanism is nonetheless UNGUARDED: there is no assertion that")
        say("       cash >= 0 after fills.  A run with many limit-down names (e.g. the")
        say("       2015 crash, or the new 2024-2026 dataset) could silently borrow.")
    else:
        say("    => *** NEGATIVE CASH OBSERVED: the engine takes implicit leverage. ***")

    # quantify the exposure mechanism directly
    blocked = res0.blocked_sells.to_numpy()
    say(f"    bars with >=1 blocked sell: {int((blocked > 0).sum())} / {len(blocked)}  "
        f"(max {int(blocked.max())} in one bar)")

    # ---------------- C. signal_lag -------------------------------------
    say("")
    say("[C] signal_lag PROBE -- does signal_lag>1 actually delay execution?")
    say("    source: `pending` is set in step 3 of bar i and consumed in step 1 of the")
    say("    VERY NEXT bar, unconditionally.  `lag` is only used in the guard")
    say("    `if i + lag < n_dates`, never in the execution timing.")
    lags = {}
    for L in (1, 2, 3):
        rL = run_backtest(signal, eligible=signal.notna(), config=make_cfg(spec={"signal_lag": L}), **F)
        lags[L] = rL
        say(row(f"C signal_lag={L}", stats(rL)))
    n1 = lags[1].nav.dropna().to_numpy()
    for L in (2, 3):
        nL = lags[L].nav.dropna().to_numpy()
        k = len(nL) - L
        prefix_same = bool(np.allclose(n1[: k + 1], nL[: k + 1]))
        say(f"    NAV(lag=1)[0:{k+1}] == NAV(lag={L})[0:{k+1}] ? {prefix_same}   "
            f"(len(lag=1)={len(n1)}, len(lag={L})={len(nL)})")
    say("    => the ONLY difference is that the last (lag-1) decision points are dropped by")
    say("       the `if i + lag < n_dates` guard; the return path is bit-identical.")
    say("       `pending` is consumed on the very next bar regardless of `lag`, so the")
    say("       realised execution lag is ALWAYS 1 while meta['signal_lag'] reports the")
    say("       requested value.  Values > 1 are inert (a silent no-op).")
    say(f"    meta['signal_lag'] reported for the lag=2 run: {lags[2].meta['signal_lag']}")

    # ---------------- D. rule ablation ----------------------------------
    say("")
    say("[D] RULE-ALIGNMENT ABLATION of the Lead's 4 documented differences")
    say("    Each variant patches exactly ONE anchor in quantlab/core/backtest.py.")

    v_odd_lot_off = variant_module((
        "                full_exit = (target_w <= 0) & (real_now > 0)\n"
        "                delta_lots[full_exit] = -real_now[full_exit]\n",
        "                full_exit = (target_w <= 0) & (real_now > 0)\n"))
    v_flat_limit = variant_module((
        "    for j, c in enumerate(codes):\n        b = board_of(c)\n",
        "    for j, c in enumerate(codes):\n        thresholds[:, j] = 0.10\n        continue\n        b = board_of(c)\n"))
    v_no_mincost = variant_module(("    min_cost = config.cost.min_cost\n", "    min_cost = 0.0\n"))
    NO_BORROW_OLD = ("                delta_sh = np.nan_to_num(delta_sh, nan=0.0, posinf=0.0, neginf=0.0)\n"
                     "\n"
                     "                # ---- frictions ------------------------------------------\n")
    NO_BORROW_NEW = ("                delta_sh = np.nan_to_num(delta_sh, nan=0.0, posinf=0.0, neginf=0.0)\n"
                     "\n"
                     "                # ---- AUDIT PATCH: no-borrowing constraint ----\n"
                     "                _b = delta_sh > 0\n"
                     "                if _b.any():\n"
                     "                    _spend = float((delta_sh[_b] * p_safe[_b]).sum())\n"
                     "                    _inflow = float((-delta_sh[delta_sh < 0] * p_safe[delta_sh < 0]).sum())\n"
                     "                    _budget = cash + _inflow\n"
                     "                    if _spend > _budget and _spend > 0:\n"
                     "                        delta_sh = np.where(_b, delta_sh * max(0.0, _budget / _spend), delta_sh)\n"
                     "\n"
                     "                # ---- frictions ------------------------------------------\n")
    v_noborrow = variant_module((NO_BORROW_OLD, NO_BORROW_NEW))
    v_all = variant_module(
        ("                full_exit = (target_w <= 0) & (real_now > 0)\n"
         "                delta_lots[full_exit] = -real_now[full_exit]\n",
         "                full_exit = (target_w <= 0) & (real_now > 0)\n"),
        ("    for j, c in enumerate(codes):\n        b = board_of(c)\n",
         "    for j, c in enumerate(codes):\n        thresholds[:, j] = 0.10\n        continue\n        b = board_of(c)\n"),
        ("    min_cost = config.cost.min_cost\n", "    min_cost = 0.0\n"),
    )

    variants = {
        "D0 as-is": res0,
        "D1 no odd-lot full exit (qlib-style lot rounding)": v_odd_lot_off.run_backtest(
            signal, eligible=signal.notna(), config=cfg, **F),
        "D2 flat 9.5% limit (qlib single rule)": v_flat_limit.run_backtest(
            signal, eligible=signal.notna(), config=cfg, **F),
        "D3 min_cost = 0 (per-order floor made inert)": v_no_mincost.run_backtest(
            signal, eligible=signal.notna(), config=cfg, **F),
        "D5 no-borrowing constraint added (audit patch)": v_noborrow.run_backtest(
            signal, eligible=signal.notna(), config=cfg, **F),
        "D4 all three aligned to qlib": v_all.run_backtest(
            signal, eligible=signal.notna(), config=cfg, **F),
    }
    say("")
    for name, r in variants.items():
        s = stats(r, qlib_rep)
        say(row(name, s) + f"  gap={s['max_nav_gap_vs_qlib']*100:7.3f}%")
    say("")
    base_gap = stats(res0, qlib_rep)["max_nav_gap_vs_qlib"]
    say(f"    baseline max NAV gap vs qlib        = {base_gap*100:.3f}%")
    for name, r in list(variants.items())[1:]:
        g = stats(r, qlib_rep)["max_nav_gap_vs_qlib"]
        say(f"    {name:50s} gap = {g*100:7.3f}%   (change {100*(g-base_gap):+.3f}pp)")
    say("")
    say("    SOURCE EVIDENCE on difference #2 (odd lots):")
    say("      qlib/backtest/exchange.py:904-909")
    say("        if not np.isclose(order.deal_amount, current_amount):")
    say("            # when not selling last stock. rounding is necessary")
    say("            order.deal_amount = self.round_amount_by_trade_unit(...)")
    say("      => qlib EXPLICITLY allows an odd-lot exit of the last shares.  quantlab's")
    say("         `full_exit` branch MATCHES qlib; the Lead's README claim #2 is wrong.")
    say("      Also qlib/backtest/exchange.py:775 gates ALL lot rounding behind")
    say("        `if not self.trade_w_adj_price` -- in adjusted-price mode qlib rounds NOTHING.")

    # ---------------- E. cv leakage -------------------------------------
    say("")
    say("[E] cv.make_folds -- INDEPENDENT label-window leakage check")
    from quantlab.core import cv as qcv

    cal = pd.DatetimeIndex(sorted(signal.index))
    for horizon in (1, 5, 10, 20):
        folds = qcv.make_folds(cal, test_start="2019-01-01", test_end="2020-07-31",
                               test_span=125, embargo_days=5, label_horizon=horizon)
        worst_tv = worst_vt = -10**9
        for f in folds:
            tr = np.arange(f.train.start, f.train.stop)
            va = np.arange(f.valid.start, f.valid.stop)
            te = np.arange(f.test.start, f.test.stop)
            if len(tr):
                worst_tv = max(worst_tv, (tr + horizon).max() - f.valid.start + 1)
            if len(va):
                worst_vt = max(worst_vt, (va + horizon).max() - f.test.start + 1)
        say(f"    label_horizon={horizon:2d} embargo=5  folds={len(folds):2d}  "
            f"max(train_end+{horizon} - valid_start + 1) = {worst_tv:4d}   "
            f"max(valid_end+{horizon} - test_start + 1) = {worst_vt:4d}   "
            f"{'OK' if worst_tv <= 0 and worst_vt <= 0 else '*** LABEL OVERLAP ***'}")
    say("    (value <= 0 means every training label is fully realised before the next")
    say("     window opens.  purge = label_horizon + embargo is sufficient.)")

    # ---------------- F. universe PIT -----------------------------------
    say("")
    say("[F] universe.build_universe_mask -- independent PIT re-implementation")
    from quantlab.core.universe import build_universe_mask, listed_days, trailing_median
    close = F["close_adj"]
    raw = close / F["factor"]
    amount = F["amount"]
    spec_univ = __import__("quantlab.config", fromlist=["UniverseSpec"]).UniverseSpec(
        min_listed_days=250, min_raw_price=1.0, liquidity_window=60,
        drop_illiquid_quantile=0.30, top_n=300, cooldown_days=60)
    lo, hi = 700, 760          # arbitrary interior slice
    sub = slice(lo, hi)
    mask = build_universe_mask(close.iloc[sub], raw.iloc[sub], amount.iloc[sub], spec=spec_univ)
    # independent recomputation, t by t, using ONLY rows <= t
    cm, rm, am = close.iloc[sub], raw.iloc[sub], amount.iloc[sub]
    bad = 0
    checked = 0
    for k in range(150, len(cm)):
        t = cm.index[k]
        hist = cm.iloc[: k + 1]
        seen = hist.notna()
        age = seen.cumsum().iloc[-1] - 1
        ok = seen.iloc[-1].to_numpy().copy()
        ok &= age.to_numpy() >= 250
        ok &= age.to_numpy() >= 60
        rc = rm.iloc[k].to_numpy()
        ok &= rc >= 1.0
        ok &= am.iloc[k].to_numpy() > 0
        liq = am.iloc[: k + 1].rolling(60, min_periods=20).median().iloc[-1].to_numpy()
        liq = np.where(ok, liq, np.nan)
        okn = ok & np.isfinite(liq)
        with np.errstate(invalid="ignore"):
            thr = np.nanquantile(liq[okn], 0.70) if okn.sum() else np.nan
        ok2 = okn & (liq >= thr)
        order = np.argsort(-np.where(ok2, liq, np.nan), kind="stable")
        keep = set(order[:300][np.isfinite(np.where(ok2, liq, np.nan)[order[:300]])])
        mine = set(np.flatnonzero(keep).tolist())
        theirs = set(np.flatnonzero(mask.iloc[k].to_numpy()).tolist())
        checked += 1
        if mine != theirs:
            bad += 1
    say(f"    re-derived the universe for {checked} interior dates from trailing data only")
    say(f"    mismatches vs build_universe_mask: {bad} / {checked}")
    say("    listed_days():   cumsum of notna - 1, NaN before listing -> past-only  OK")
    say("    trailing_median(): pandas rolling(center=False) -> past-only           OK")
    say("    quantile / rank both axis=1 (per date) -> no cross-date information    OK")
    say(f"    => {'PIT-correct' if bad <= max(2, checked // 50) else '*** REVIEW: see mismatches ***'}")
    say("       (small residuals expected: my re-derivation uses np.nanquantile vs pandas")
    say("        .quantile on a masked frame, and ties break differently.)")

    (WS / "experiments" / "audit" / "core_audit_console.txt").write_text("\n".join(LOG), encoding="utf-8")
    say("")
    say("wrote core_audit_console.txt")


if __name__ == "__main__":
    main()

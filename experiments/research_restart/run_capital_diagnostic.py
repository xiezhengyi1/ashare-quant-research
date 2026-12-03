"""2023 engineering replay for the user's 100k CNY account; no model selection."""
import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, equal_weight_weights, run_backtest
from quantlab.core.io import Panel
from quantlab.core.metrics import performance_report

OUT = Path(__file__).resolve().parent


def main(mechanism=False, daily_weight_limit=False, drawdown_budget=False):
    constraints = json.loads((OUT / "constraints.json").read_text(encoding="utf-8"))
    initial = constraints["initial_cash_cny"]
    panel = Panel(ROOT / "data/qlib/cn_data_v2")
    calendar = panel.calendar[(panel.calendar >= "2022-01-01") & (panel.calendar <= "2023-12-31")]
    pool = panel.instruments("univ_liquid300")
    mask = pool.mask(calendar, pool.codes())
    codes = list(mask.columns[mask.any(axis=0)])
    mask = mask[codes]
    print(f"loading {len(codes)} codes, {len(calendar)} sessions", flush=True)
    frames = {f: panel.load(f, codes=codes, start=calendar[0], end=calendar[-1])
              for f in ["close", "open", "factor", "volume"]}
    scale = panel.volume_scale()
    amount = frames["close"] * frames["volume"] * scale
    raw = frames["close"] / frames["factor"]
    momentum = frames["close"] / frames["close"].shift(20) - 1
    dates = calendar[calendar >= "2023-01-01"]
    constant = pd.DataFrame(1.0, index=dates, columns=codes)
    cost = CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5, slippage_bps=5)
    spec = PortfolioSpec(top_k=50, n_drop=1, max_weight=constraints["max_single_stock_weight"] if mechanism else 0.05,
                         signal_lag=1, deal_price="open", risk_degree=0.95,
                         rebalance_mode="target_weights", participation_limit=0.1)
    config = BacktestConfig(spec=spec, cost=cost, initial_cash=initial, rebalance_every=5,
                            enforce_weight_limit=daily_weight_limit,
                            drawdown_limits=tuple(constraints["drawdown_limits"]) if drawdown_budget else None)

    def pool_equal(i, scores, eligible, held, nav):
        selected = np.flatnonzero(eligible & np.isfinite(scores))
        return {int(j): 0.95 / len(selected) for j in selected}

    def momentum_equal(i, scores, eligible, held, nav):
        weights = equal_weight_weights(scores, eligible, held, top_k=50)
        return {j: w * 0.95 for j, w in weights.items()}

    def momentum_k(k):
        def weights(i, scores, eligible, held, nav):
            selected = equal_weight_weights(scores, eligible, held, top_k=k)
            return {j: min(w * 0.95, constraints["max_single_stock_weight"]) for j, w in selected.items()}
        return weights

    prefix = "holding_count_mechanism" if mechanism else "capital_diagnostic"
    if daily_weight_limit:
        prefix += "_daily_limit"
    if drawdown_budget:
        prefix += "_drawdown_budget"
    strategies = [(f"momentum20_top{k}_executable", momentum.loc[dates], momentum_k(k), k)
                  for k in [8, 12, 16]] if mechanism else [
                  ("pool_equal_executable", constant, pool_equal, 300),
                  ("momentum20_top50_executable", momentum.loc[dates], momentum_equal, 50)]

    report = {"purpose": "engineering diagnostic, not strategy selection or independent validation",
              "initial_cash_cny": initial, "max_tolerated_drawdown": constraints["max_tolerated_drawdown"],
              "period": [str(dates[0].date()), str(dates[-1].date())],
              "universe": "univ_liquid300 (archived rules-based pool; not a candidate recommendation)",
              "instrument_sha256": hashlib.sha256((panel.root / "instruments/univ_liquid300.txt").read_bytes()).hexdigest(),
              "volume_scale": scale, "fee_assumptions": vars(cost), "rebalance_every": 5,
              "models_trained": False, "holdout_used": False,
              "target_single_stock_weight_limit": spec.max_weight, "strategies": {}}
    daily = pd.DataFrame(index=dates)
    for name, signal, fn, k in strategies:
        result = run_backtest(signal, close_adj=frames["close"], open_adj=frames["open"],
                              factor=frames["factor"], amount=amount, eligible=mask,
                              config=replace(config, spec=replace(spec, top_k=k)), weight_fn=fn)
        perf = performance_report(result.returns, result.nav, turnover=result.turnover, cost=result.cost)
        report["strategies"][name] = {
            **perf.to_dict(), "final_nav_cny": float(result.nav.iloc[-1]),
            "mean_equity_exposure": float(result.weights.sum(axis=1).mean()),
            "mean_holdings": float(result.n_holdings.mean()),
            "max_observed_single_stock_weight": float(result.weights.to_numpy().max()),
            "end_of_day_single_weight_breach_days": int((result.weights.max(axis=1) > spec.max_weight + 1e-6).sum()),
            "half_budget_days": int((result.drawdown_state == 1).sum()),
            "exit_paused_days": int((result.drawdown_state == 2).sum()),
            "first_half_budget_date": str(result.drawdown_state.index[result.drawdown_state == 1][0].date())
                if (result.drawdown_state == 1).any() else None,
            "first_exit_paused_date": str(result.drawdown_state.index[result.drawdown_state == 2][0].date())
                if (result.drawdown_state == 2).any() else None,
            "min_cash_cny": result.meta["min_cash"],
            "cash_shortfall_days": result.meta["cash_shortfall_days"],
            "writeoff_loss_cny": float(result.writeoff_loss.sum()),
            "trade_orders": len(result.trades),
            "trade_fees_cny": float(result.trades.fee_cny.sum()),
            "cash_reconciliation_error_cny": float(result.cash.iloc[-1] - initial
                - result.trades.cash_change_cny.sum() - result.meta["writeoff_recovery_cny"]),
            "within_drawdown_threshold_this_diagnostic_period": perf.max_drawdown >= -constraints["max_tolerated_drawdown"],
            "strategy_accepted": False,
            "execution": result.meta}
        daily[f"{name}_nav"] = result.nav
        daily[f"{name}_exposure"] = result.weights.sum(axis=1)
        daily[f"{name}_holdings"] = result.n_holdings
        daily[f"{name}_cost_nav_ratio"] = result.cost
        daily[f"{name}_cash_cny"] = result.cash
        daily[f"{name}_drawdown_state"] = result.drawdown_state
        daily[f"{name}_known_drawdown"] = result.decision_drawdown
        result.trades.to_csv(OUT / f"{prefix}_{name}_trades.csv", index=False)
        print(name, json.dumps(report["strategies"][name], ensure_ascii=False), flush=True)
    marks = frames["close"].ffill()
    gross = marks.pct_change(fill_method=None).where(mask.shift(1, fill_value=False)).mean(axis=1).loc[dates]
    daily["pool_equal_ideal_gross_nav"] = initial * (1 + gross).cumprod()
    per_name_budget = 0.95 * initial / mask.sum(axis=1)
    unaffordable = (raw * 100 > per_name_budget.to_numpy()[:, None]) & mask
    report["mean_pool_fraction_unaffordable_at_initial_equal_allocation"] = float(
        (unaffordable.loc[dates].sum(axis=1) / mask.loc[dates].sum(axis=1)).mean())
    report["limitations"] = ["2023 alone cannot establish drawdown safety or alpha",
                              "no verified historical ST or auction-volume data",
                              "fixed project fees, not the user's broker quote",
                              "previous-session turnover is only an order-size proxy",
                              "illiquid300 pool historical drawdowns are large; not a proposed live portfolio"]
    (OUT / f"{prefix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    daily.to_csv(OUT / f"{prefix}_daily.csv", index_label="date")
    print(f"saved {prefix}.json and {prefix}_daily.csv", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mechanism", action="store_true")
    parser.add_argument("--daily-weight-limit", action="store_true")
    parser.add_argument("--drawdown-budget", action="store_true")
    args = parser.parse_args()
    main(args.mechanism, args.daily_weight_limit, args.drawdown_budget)

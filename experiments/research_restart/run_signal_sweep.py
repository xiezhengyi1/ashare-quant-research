"""One registered exploratory batch; historical replay is not validation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.research_restart.strategy_signals import make_signals, portfolio_weights
from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest
from quantlab.core.io import Panel
from quantlab.core.metrics import performance_report

OUT = Path(__file__).resolve().parent / "signal_sweep_01"
SIGNALS = ["momentum20", "momentum252_skip20", "reversal5", "low_volatility60",
           "risk_scaled_momentum", "trend_pullback"]
MODES = [("weekly_open", 5, "open", None), ("monthly_open", 20, "open", None),
         ("weekly_buffer_open", 5, "open", 24), ("weekly_next_close", 5, "close", None)]
SOURCES = {
    "reversal": "https://www.quantconnect.com/research/15311/short-term-reversal-strategy-in-stocks/",
    "low_volatility": "https://www.quantconnect.com/research/15381/volatility-effect-in-stocks/",
    "trend_pullback": "https://www.quantconnect.com/research/15293/momentum-short-term-reversal-strategy/",
    "momentum": "https://www.aqr.com/Insights/Research/Journal-Article/Fact-Fiction-and-Momentum-Investing",
    "volatility_normalization_inspiration": "https://www.quantconnect.com/research/15304/residual-momentum/",
}


def main():
    OUT.mkdir()
    constraints = json.loads((OUT.parent / "constraints.json").read_text(encoding="utf-8"))
    configs = [(f"{signal}__{mode}", signal, every, price, buffer)
               for signal in SIGNALS for mode, every, price, buffer in MODES]
    configs += [("liquidity_equal12_control", "liquidity60", 5, "open", None)]
    episodes = [("continuous_2019_2023", "2019-01-01", "2023-12-31")]
    episodes += [(str(y), f"{y}-01-01", f"{y}-12-31") for y in range(2019, 2024)]
    pool_path = ROOT / "data/qlib/cn_data_v2/instruments/univ_liquid300.txt"
    old_trials = ROOT / "experiments/alpha_lab/trials.jsonl"
    registration = {
        "registered_date": "2026-10-03", "purpose": "exploratory hypothesis comparison, not model acceptance",
        "candidate_configurations": 24, "controls": 1, "scenario_replays": 150,
        "constraints": constraints, "sources": SOURCES,
        "configs": configs, "episodes": episodes, "target_count": 12, "target_equity": .95,
        "annual_episodes": "separate fresh-capital diagnostics, NOT automatic annual resumption after pause",
        "continuous_episode": "authoritative replay of the user's latched pause rule; never reopens after exit",
        "warmup": "2017-2018 trailing observations", "models_trained": False, "holdout_used": False,
        "prior_model_trial_rows": len(old_trials.read_text(encoding="utf-8").splitlines()),
        "prior_model_trial_file_sha256": hashlib.sha256(old_trials.read_bytes()).hexdigest(),
        "pool_sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest(),
        "source_sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in [
            "quantlab/core/backtest.py", "experiments/research_restart/strategy_signals.py",
            "experiments/research_restart/run_signal_sweep.py"]},
        "adaptations": "long-only A shares; reversal5 vs published monthly reversal; volatility60 vs published252; trend-pullback equal-rank mix vs published GARR; raw momentum/vol is NOT Fama-French residual momentum",
        "stop": "no new configs added after results; no negative cash; cash reconciliation <0.01 CNY; no buys after paused state",
        "limitations": ["archived rule pool, historical ST and auction volume not verified",
                        "fixed project cost assumptions, not broker/date-specific quotations",
                        "close-price fills are next-close approximations, not guaranteed auction execution",
                        "many related historical attempts do not create independent out-of-sample evidence"],
    }
    (OUT / "registration.json").write_text(json.dumps(registration, ensure_ascii=False, indent=2), encoding="utf-8")
    journal = (OUT / "trials.jsonl").open("w", encoding="utf-8")
    for name, signal, every, price, buffer in configs:
        journal.write(json.dumps({"event": "registered", "config_id": name,
                                  "signal": signal, "rebalance_every": every,
                                  "deal_price": price, "buffer_rank": buffer}) + "\n")
    journal.flush()
    panel = Panel(ROOT / "data/qlib/cn_data_v2", volume_scale=100.)
    calendar = panel.calendar[(panel.calendar >= "2017-01-01") & (panel.calendar <= "2023-12-31")]
    pool = panel.instruments("univ_liquid300")
    mask = pool.mask(calendar, pool.codes())
    codes = list(mask.columns[mask.any(axis=0)])
    mask = mask[codes]
    print(f"registered 24 candidates + 1 control; loading {len(codes)} codes", flush=True)
    frames = {f: panel.load(f, codes=codes, start=calendar[0], end=calendar[-1])
              for f in ["close", "open", "factor", "volume"]}
    amount = frames["close"] * frames["volume"] * 100.
    signals = make_signals(frames["close"], mask)
    signals["liquidity60"] = amount.rolling(60, min_periods=60).median()
    coverage = {name: float((signal.loc["2019":].notna() & mask.loc["2019":]).to_numpy().sum()
                           / mask.loc["2019":].to_numpy().sum()) for name, signal in signals.items()}
    (OUT / "signal_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    rows = []
    cost = CostModel(buy_cost=.0005, sell_cost=.0015, min_cost=5., slippage_bps=5.)
    for name, signal_name, every, price, buffer in configs:
        for episode, start, end in episodes:
            dates = calendar[(calendar >= start) & (calendar <= end)]
            spec = PortfolioSpec(top_k=12, n_drop=1, max_weight=.15, signal_lag=1,
                                 deal_price=price, risk_degree=.95,
                                 rebalance_mode="target_weights", participation_limit=.1)
            cfg = BacktestConfig(spec=spec, cost=cost, initial_cash=100000.,
                                 rebalance_every=every, enforce_weight_limit=True,
                                 drawdown_limits=(.08, .10))
            weights = lambda i, scores, eligible, held, nav: portfolio_weights(
                scores, eligible, held, top_k=12, buffer_rank=buffer)
            result = run_backtest(signals[signal_name].loc[dates], close_adj=frames["close"],
                                  open_adj=frames["open"], factor=frames["factor"],
                                  amount=amount, eligible=mask, config=cfg, weight_fn=weights)
            error = float(result.cash.iloc[-1] - cfg.initial_cash
                          - result.trades.cash_change_cny.sum() - result.meta["writeoff_recovery_cny"])
            assert result.meta["cash_shortfall_days"] == 0
            assert abs(error) < .01
            paused_orders = result.trades.date.map(result.drawdown_state).eq(2)
            assert not (paused_orders & result.trades.adjusted_shares.gt(0)).any()
            row = {"config_id": name, "signal": signal_name, "episode": episode,
                   **performance_report(result.returns, result.nav,
                                        turnover=result.turnover, cost=result.cost).to_dict(),
                   "final_nav_cny": float(result.nav.iloc[-1]),
                   "mean_equity_exposure": float(result.weights.sum(axis=1).mean()),
                   "mean_holdings": float(result.n_holdings.mean()),
                   "fees_cny": float(result.trades.fee_cny.sum()), "orders": len(result.trades),
                   "pause_days": int(result.drawdown_state.eq(2).sum()),
                   "first_pause_date": str(result.drawdown_state.index[result.drawdown_state.eq(2)][0].date())
                       if result.drawdown_state.eq(2).any() else None,
                   "cash_reconciliation_error_cny": error, "strategy_accepted": False,
                   "execution": result.meta}
            rows.append(row)
            run_dir = OUT / name / episode
            run_dir.mkdir(parents=True)
            result.trades.to_csv(run_dir / "trades.csv", index=False)
            pd.DataFrame({"nav": result.nav, "cash": result.cash, "returns": result.returns,
                          "equity_exposure": result.weights.sum(axis=1), "holdings": result.n_holdings,
                          "drawdown_state": result.drawdown_state, "known_drawdown": result.decision_drawdown,
                          "blocked_buys": result.blocked_buys, "blocked_sells": result.blocked_sells}).to_csv(run_dir / "daily.csv")
            journal.write(json.dumps({"event": "completed", **row}, ensure_ascii=False) + "\n")
            journal.flush()
            print(f"{len(rows)}/150 {name} {episode}: return={row['total_return']:.2%} DD={row['max_drawdown']:.2%} exposure={row['mean_equity_exposure']:.2%}", flush=True)
    journal.close()
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in row.items() if k != "execution"} for row in rows]).to_csv(OUT / "summary.csv", index=False)
    print("completed 150 replays; every candidate remains unaccepted", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-name", default="signal_sweep_01")
    OUT = OUT.parent / parser.parse_args().output_name
    main()

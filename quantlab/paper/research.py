"""Registered volume/reversal experiment. Reuses quantlab's execution engine."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest
from quantlab.core.io import Panel
from quantlab.core.metrics import performance_report

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/paper_volume_20261009"


def weights(i, scores, eligible, held, nav):
    candidates = np.flatnonzero(eligible & np.isfinite(scores))
    selected = candidates[np.argsort(-scores[candidates], kind="stable")][:12]
    return {int(j): min(.95 / len(selected), .15) for j in selected}


def main():
    OUT.mkdir()
    registration = {
        "date": "2026-10-09", "period": ["2019-01-01", "2023-12-31"], "warmup_start": "2018-01-01",
        "kind": "exploratory historical replay, NOT forward paper returns or untouched holdout",
        "hypothesis": "abnormally high volume with falling prices, with and without intraday recovery",
        "volume_measure": "raw shares = stored volume * factor * 100; NOT turnover rate",
        "abnormal": "above preceding 60 observed sessions' 90th percentile; threshold excludes event day",
        "recovery": "negative close/previous-close return, closing location within daily high-low >= 0.65",
        "configurations": ["down_high_volume", "down_high_volume_recovery", "reversal5_control", "liquidity_control"],
        "cost_multipliers": [1, 2], "replays": 8, "rebalance_every": 5,
        "execution": "signal at close, next observed session open; same frozen quantlab core",
        "virtual_cash": 100000, "single_name_cap": .15, "drawdown_limits": [.08, .10],
        "selection": "no parameter changes after viewing results; no automatic promotion",
        "limitations": ["Historical float shares and complete turnover unavailable; no direct turnover hypothesis test",
                        "Historical ST, corporate-action and auction liquidity metadata incomplete",
                        "Event-study windows overlap; event count is not independent sample size",
                        "Historical period previously explored in this project; not independent validation",
                        "No timestamped historical sentiment series, so sentiment lead/lag remains untested"],
        "source_sha256": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                          ["quantlab/core/backtest.py", "quantlab/paper/research.py"]},
    }
    (OUT / "registration.json").write_text(json.dumps(registration, ensure_ascii=False, indent=2), encoding="utf-8")
    panel = Panel(ROOT / "data/qlib/cn_data_v2", volume_scale=100.)
    calendar = panel.calendar[(panel.calendar >= "2018-01-01") & (panel.calendar <= "2024-02-15")]
    pool = panel.instruments("univ_liquid300")
    mask = pool.mask(calendar, pool.codes())
    codes = [c for c in mask.columns if mask[c].any() and not c.startswith("BJ")]
    mask = mask[codes]
    print(f"Loading {len(codes)} historical instruments", flush=True)
    frames = {f: panel.load(f, codes=codes, start=calendar[0], end=calendar[-1])
              for f in ["open", "close", "high", "low", "volume", "factor"]}
    close = frames["close"]
    ret = close.pct_change(fill_method=None)
    shares = frames["volume"] * frames["factor"] * 100.
    high_volume = shares.gt(shares.shift(1).rolling(60, min_periods=60).quantile(.9))
    location = (close - frames["low"]) / (frames["high"] - frames["low"]).replace(0, np.nan)
    conditions = {
        "down_control": ret.lt(0), "up_control": ret.gt(0),
        "down_high_volume": high_volume & ret.lt(0),
        "up_high_volume": high_volume & ret.gt(0),
        "down_high_volume_recovery": high_volume & ret.lt(0) & location.ge(.65),
        "up_high_volume_fade": high_volume & ret.gt(0) & location.le(.35),
    }
    dates = calendar[(calendar >= "2019-01-01") & (calendar <= "2023-12-31")]
    benchmark_open = panel.load("open", codes=["SH000300"], start=calendar[0], end=calendar[-1])["SH000300"]
    event_rows = []
    for horizon in (1, 5, 20):
        forward = frames["open"].shift(-1-horizon) / frames["open"].shift(-1) - 1
        bench = benchmark_open.shift(-1-horizon) / benchmark_open.shift(-1) - 1
        for name, condition in conditions.items():
            sample = forward.loc[dates].where((condition & mask).loc[dates])
            daily = sample.mean(axis=1).dropna()
            event_rows.append({"condition": name, "horizon": horizon, "events": int(sample.count().sum()),
                               "event_dates": len(daily), "mean_daily_equalweight_forward_return": float(daily.mean()),
                               "mean_excess_vs_csi300": float((daily-bench.reindex(daily.index)).mean()),
                               "positive_event_fraction": float(sample.gt(0).sum().sum() / sample.count().sum())})
    pd.DataFrame(event_rows).to_csv(OUT / "events.csv", index=False)
    amount = close * frames["volume"] * 100.
    signals = {
        "down_high_volume": (-ret).where(conditions["down_high_volume"]),
        "down_high_volume_recovery": (-ret).where(conditions["down_high_volume_recovery"]),
        "reversal5_control": -(close / close.shift(5) - 1),
        "liquidity_control": amount.rolling(60, min_periods=60).median(),
    }
    rows = []
    for name, signal in signals.items():
        for multiplier in (1, 2):
            cost = CostModel(buy_cost=.0005*multiplier, sell_cost=.0015*multiplier,
                             min_cost=5.*multiplier, slippage_bps=5.*multiplier)
            cfg = BacktestConfig(spec=PortfolioSpec(top_k=12, max_weight=.15, signal_lag=1,
                                deal_price="open", risk_degree=.95, rebalance_mode="target_weights"),
                                cost=cost, initial_cash=100000, rebalance_every=5,
                                enforce_weight_limit=True, drawdown_limits=(.08, .10))
            result = run_backtest(signal.loc[dates], close_adj=close, open_adj=frames["open"],
                                  factor=frames["factor"], amount=amount, eligible=mask,
                                  config=cfg, weight_fn=weights)
            error = float(result.cash.iloc[-1]-100000-result.trades.cash_change_cny.sum()-result.meta["writeoff_recovery_cny"])
            assert abs(error) < .01
            assert result.meta["cash_shortfall_days"] == 0
            assert not (result.trades.date.map(result.drawdown_state).eq(2) & result.trades.adjusted_shares.gt(0)).any()
            report = performance_report(result.returns, result.nav, turnover=result.turnover, cost=result.cost).to_dict()
            # No selected-strategy Sharpe claim: this small batch follows extensive earlier trials.
            report.pop("sharpe")
            row = {"strategy": name, "cost_multiplier": multiplier, **report,
                   "final_nav": float(result.nav.iloc[-1]), "fees": float(result.trades.fee_cny.sum()),
                   "orders": len(result.trades), "pause_days": int(result.drawdown_state.eq(2).sum()),
                   "cash_error": error, "accepted": False}
            rows.append(row)
            prefix = f"{name}_cost{multiplier}"
            pd.DataFrame({"nav": result.nav, "cash": result.cash, "risk_state": result.drawdown_state}).to_csv(OUT / f"{prefix}_daily.csv")
            result.trades.to_csv(OUT / f"{prefix}_trades.csv", index=False)
            print(json.dumps(row), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

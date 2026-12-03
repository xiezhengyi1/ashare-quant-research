"""Small registered turnover study; no writes to the forward paper account."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest
from quantlab.core.io import Panel
from quantlab.core.metrics import performance_report
from quantlab.paper.broker import SYMBOLS
from quantlab.paper.ifind import query
from quantlab.paper.research import weights

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/paper_turnover_20261009"
PERIODS = [("2024-10-01", "2024-12-31"), ("2025-01-01", "2025-03-31"),
           ("2025-04-01", "2025-06-30"), ("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31")]


def fetch_period(job):
    symbol, start, end = job
    path = OUT / "raw" / f"{symbol}_{start}_{end}.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = query("get_security_indicators", {"market": "A股", "query":
            f"请返回{symbol}在{start}至{end}逐个交易日的换手率（流通股本口径，单位%）完整序列，明确每行交易日期。不要其他指标，不省略中间交易日。"})
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    answer = payload["data"]["answer"]
    if "截断" in answer or "部分数据" in answer:
        raise ValueError(f"Truncated data: {path.name}")
    rows = []
    for line in answer.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells[0] != symbol:
            continue
        date = pd.Timestamp(cells[2])
        if not pd.Timestamp(start) <= date <= pd.Timestamp(end):
            raise ValueError(f"Date outside requested period: {path.name}")
        if cells[3]:
            value = float(cells[3])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid turnover: {path.name}")
            rows.append({"symbol": symbol, "date": date, "turnover_pct": value})
    print(f"Fetched {symbol} {start}..{end}: {len(rows)} trading rows", flush=True)
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "raw").mkdir(exist_ok=True)
    registration = {
        "date": "2026-10-09", "sample": list(SYMBOLS), "test_period": ["2025-01-01", "2025-12-31"],
        "turnover_source": "iFinD get_security_indicators, historical float-share turnover requested, unit percent",
        "price_source": "local Qlib adjusted OHLC; observed trading calendar; forward labels extend into 2026",
        "scope": "four convenience-selected surviving main-board stocks; exploratory, not all-A-share evidence",
        "threshold": "turnover > trailing 60 sessions' 90th percentile, excluding current session",
        "recovery": "daily return<0 and (close-low)/(high-low)>=0.65",
        "fade": "daily return>0 and (close-low)/(high-low)<=0.35",
        "events": "next-open entry to open 1/5/20 sessions later; no fees or execution assumptions in event means",
        "strategies": ["down_high_turnover", "down_high_turnover_recovery", "down_control"],
        "cost_multipliers": [1, 2], "rebalance_sessions": 5, "initial_cash": 100000,
        "max_name_weight": .15, "drawdown_limits": [.08, .10], "promotion": "none",
        "limitations": ["small chosen sample, selection bias", "overlapping event windows", "no historical sentiment dataset",
                        "not an untouched holdout", "no parameter changes after viewing this batch", "not real forward paper P&L"],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    reg = OUT / "registration.json"
    if reg.exists():
        original = json.loads(reg.read_text(encoding="utf-8"))
        if {k:v for k,v in original.items() if k != "source_sha256"} != {k:v for k,v in registration.items() if k != "source_sha256"}:
            raise ValueError("Registration differs: use a new experiment directory")
    else:
        reg.write_text(json.dumps(registration, ensure_ascii=False, indent=2), encoding="utf-8")
    jobs = [(symbol, start, end) for symbol in SYMBOLS for start, end in PERIODS]
    (OUT / "execution_provenance.json").write_text(json.dumps({"source_sha256":registration["source_sha256"],
        "repair": "Serial retrieval after a protocol error; include turnover and costs in performance_report. No strategy parameters changed; no results existed before repair."},indent=2),encoding="utf-8")
    groups = [fetch_period(job) for job in jobs]
    observations = pd.DataFrame([row for group in groups for row in group])
    observations.to_csv(OUT / "turnover.csv", index=False)
    panel = Panel(ROOT / "data/qlib/cn_data_v2", volume_scale=100.)
    calendar = panel.calendar[(panel.calendar >= "2024-10-01") & (panel.calendar <= "2026-02-15")]
    codes = [s[-2:] + s[:6] for s in SYMBOLS]
    frames = {f: panel.load(f, codes=codes, start=calendar[0], end=calendar[-1])
              for f in ("open", "close", "high", "low", "factor", "volume")}
    turnover = observations.pivot(index="date", columns="symbol", values="turnover_pct")
    turnover.columns = [s[-2:] + s[:6] for s in turnover.columns]
    turnover = turnover.reindex(index=calendar, columns=codes)
    expected = frames["close"].loc[:"2025-12-31"].notna()
    missing = expected & turnover.loc[:"2025-12-31"].isna()
    if missing.any().any():
        raise ValueError(f"Missing turnover on {int(missing.sum().sum())} observed-price rows")
    close = frames["close"]
    returns = close.pct_change(fill_method=None)
    high_turnover = turnover.gt(turnover.shift(1).rolling(60, min_periods=60).quantile(.9))
    location = (close-frames["low"]) / (frames["high"]-frames["low"]).replace(0, np.nan)
    ready = turnover.shift(1).rolling(60, min_periods=60).count().eq(60)
    conditions = {"down_control": returns.lt(0) & ready, "up_control": returns.gt(0) & ready,
                  "down_high_turnover": returns.lt(0) & high_turnover,
                  "up_high_turnover": returns.gt(0) & high_turnover,
                  "down_high_turnover_recovery": returns.lt(0) & high_turnover & location.ge(.65),
                  "up_high_turnover_fade": returns.gt(0) & high_turnover & location.le(.35)}
    dates = calendar[(calendar >= "2025-01-01") & (calendar <= "2025-12-31")]
    rows = []
    for h in (1, 5, 20):
        forward = frames["open"].shift(-1-h) / frames["open"].shift(-1) - 1
        for name, condition in conditions.items():
            event = forward.loc[dates].where(condition.loc[dates])
            n = int(event.count().sum())
            rows.append({"condition": name, "horizon": h, "events": n,
                         "mean_event_return": float(event.sum().sum()/n) if n else None,
                         "positive_fraction": float(event.gt(0).sum().sum()/n) if n else None})
    pd.DataFrame(rows).to_csv(OUT / "events.csv", index=False)
    amount = close * frames["volume"] * 100
    replays = []
    for name in registration["strategies"]:
        signal = (-returns).where(conditions[name])
        for multiplier in (1, 2):
            cfg = BacktestConfig(spec=PortfolioSpec(top_k=4, max_weight=.15, rebalance_mode="target_weights"),
                cost=CostModel(buy_cost=.0005*multiplier, sell_cost=.0015*multiplier, min_cost=5*multiplier, slippage_bps=5*multiplier),
                initial_cash=100000, rebalance_every=5, enforce_weight_limit=True, drawdown_limits=(.08, .10))
            result = run_backtest(signal.loc[dates], close_adj=close, open_adj=frames["open"], factor=frames["factor"],
                                  amount=amount, eligible=close.notna(), config=cfg, weight_fn=weights)
            error = float(result.cash.iloc[-1]-100000-result.trades.cash_change_cny.sum()-result.meta["writeoff_recovery_cny"])
            assert abs(error) < .01 and result.meta["cash_shortfall_days"] == 0
            assert not (result.trades.date.map(result.drawdown_state).eq(2) & result.trades.adjusted_shares.gt(0)).any()
            report = performance_report(result.returns, result.nav, turnover=result.turnover, cost=result.cost).to_dict()
            report.pop("sharpe")
            row = {"strategy": name, "cost_multiplier": multiplier, **report, "orders": len(result.trades),
                   "fees": float(result.trades.fee_cny.sum()), "final_nav": float(result.nav.iloc[-1]), "accepted": False}
            replays.append(row)
            result.trades.to_csv(OUT / f"{name}_cost{multiplier}_trades.csv", index=False)
            pd.DataFrame({"nav": result.nav, "cash": result.cash, "risk_state": result.drawdown_state}).to_csv(OUT / f"{name}_cost{multiplier}_daily.csv")
            print(f"Replay {name} cost{multiplier}: return={report['total_return']:.4%}, orders={row['orders']}", flush=True)
    pd.DataFrame(replays).to_csv(OUT / "comparison.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(replays, indent=2), encoding="utf-8")
    print("Completed. No strategy was promoted or submitted to the paper account.", flush=True)


if __name__ == "__main__":
    main()

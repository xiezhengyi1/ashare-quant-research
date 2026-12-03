"""Three ETF rules with chronological selection and frozen 2026 evaluation."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig, run_funds
from quantlab.core.fund_dividends import CashDistribution

from .collect import CODES, OUT


CAPITAL = 200_000
TRAIN = {"2024": ("2024-04-08", "2024-12-31"), "2025": ("2025-01-01", "2025-12-31")}
TEST = ("2026-01-01", "2026-11-30")
BASE = CostModel(buy_cost=0, sell_cost=0, min_cost=5, slippage_bps=5, stamp_duty=0)
STRESS = CostModel(buy_cost=.0003, sell_cost=.0003, min_cost=5, slippage_bps=10, stamp_duty=0)
DIVIDENDS = Path(__file__).resolve().parents[1] / "multiasset_etf_20261010" / "verified_distributions_all.json"


@dataclass(frozen=True)
class Rule:
    family: str
    lookback: int
    step: int

    @property
    def name(self):
        return f"{self.family}_{self.lookback}d_{self.step}d"


def decisions(total, dates, rule):
    momentum = total.pct_change(rule.lookback)
    trend = total > total.rolling(rule.lookback).mean()
    weekly_move = total.pct_change(5)
    if rule.family == "trend":
        scores = (total / total.rolling(rule.lookback).mean() - 1).where(trend)
    elif rule.family == "momentum":
        scores = momentum.where(momentum > 0)
    else:
        scores = (-weekly_move).where(trend & (weekly_move < 0))
    targets = pd.DataFrame(np.nan, index=dates, columns=total.columns)
    for day in dates[::rule.step]:
        picks = scores.loc[day].dropna().nlargest(2).index
        targets.loc[day] = 0.
        targets.loc[day, picks] = .45
    return targets


def main():
    frames = pd.read_csv(OUT / "ifind_daily.csv", dtype={"date": str})
    frames.date = pd.to_datetime(frames.date, format="%Y%m%d")
    prices = frames.pivot(index="date", columns="code", values=["open", "close", "volume"])
    opens, closes, volume = (prices[field].loc[:, list(CODES)] for field in ("open", "close", "volume"))
    assert not prices.isna().any().any() and closes.index.is_monotonic_increasing
    distribution_records = json.loads(DIVIDENDS.read_text(encoding="utf-8"))
    events = [CashDistribution("510300.SH", r["record_date"], r["ex_date"], r["payment_date"], r["per_share"])
              for r in distribution_records if r["code"] == "SH510300"]
    distributions = closes * 0
    for event in events:
        distributions.loc[event.ex_date, event.code] = event.per_share
    previous = closes.shift() - distributions
    limit = pd.DataFrame({"510300.SH": .10, "513120.SH": .10, "588000.SH": .20}, index=closes.index)
    assert ((opens.div(previous).sub(1).abs() <= limit + .001 / previous) | previous.isna()).all().all()
    assert ((closes.div(previous).sub(1).abs() <= limit + .001 / previous) | previous.isna()).all().all()
    total = ((closes + distributions).div(closes.shift())).fillna(1).cumprod()
    history = []

    def execute(period, span, label, targets, cost=BASE, case="base", lag=1):
        start, end = span
        local = [e for e in events if start <= e.record_date <= end]
        fitted = run_funds(opens.loc[start:end], closes.loc[start:end], volume.loc[start:end],
                           targets, limit.loc[start:end], local,
                           FundConfig(cost, initial_cash=CAPITAL, lag=lag, max_weight=1.0,
                                      gross_limit=1.0, half_drawdown=2., exit_drawdown=2.))
        daily, trades = fitted["daily"], fitted["trades"]
        nav = daily.nav
        assert (daily.cash >= 0).all() and (trades.shares % 100 == 0).all()
        assert abs(daily.cash.iloc[-1] - CAPITAL - trades.cash_change.sum() - daily.dividend_cash.sum()) < 1e-6
        row = dict(period=period, label=label, case=case, nav=float(nav.iloc[-1]),
                   net_return=float(nav.iloc[-1]/CAPITAL-1), max_drawdown=float((nav/nav.cummax()-1).min()),
                   orders=len(trades), fees_and_slippage=float(trades.fee.sum()),
                   exposure=float(daily.exposure.mean()))
        history.append(row)
        return row, fitted

    rules = [Rule(family, days, step) for family in ("trend", "momentum", "pullback")
             for days in (20, 40, 60) for step in (5, 10)]
    ranking = []
    for rule in rules:
        scores = []
        for period, span in TRAIN.items():
            targets = decisions(total, closes.loc[slice(*span)].index, rule)
            for case, cost in (("base", BASE), ("stress", STRESS)):
                row, _ = execute(period, span, rule.name, targets, cost, case)
                scores.append(row["net_return"] + row["max_drawdown"])
        ranking.append(dict(name=rule.name, score=min(scores), mean_score=sum(scores)/len(scores)))
    ranking.sort(key=lambda row: (row["score"], row["mean_score"]), reverse=True)
    selected = next(rule for rule in rules if rule.name == ranking[0]["name"])
    pd.DataFrame(ranking).to_csv(OUT / "training_ranking.csv", index=False)

    test_dates = closes.loc[slice(*TEST)].index
    targets = decisions(total, test_dates, selected)
    prefix = decisions(total.iloc[:-2], test_dates[:-2], selected)
    pd.testing.assert_frame_equal(targets.iloc[:-2], prefix)
    for case, cost, lag in (("base", BASE, 1), ("stress", STRESS, 1), ("delay", BASE, 2)):
        _, result = execute("2026", TEST, selected.name, targets, cost, case, lag)
        if case == "base":
            for key in ("daily", "trades", "positions", "dividends"):
                result[key].to_csv(OUT / f"{key}_2026.csv")
    end_without_rally = str(test_dates[-3].date())
    execute("2026_to_pre_rally", (TEST[0], end_without_rally), selected.name, targets.loc[:end_without_rally])

    benchmarks = ("equal_buy_hold", "quarter_buy_hold", *CODES)
    for period, span in {**TRAIN, "2026": TEST}.items():
        dates = closes.loc[slice(*span)].index
        for label in benchmarks:
            baseline = pd.DataFrame(np.nan, index=dates, columns=CODES)
            baseline.iloc[0] = {"equal_buy_hold": .30, "quarter_buy_hold": .25 / 3}.get(label, 0.)
            if label in CODES:
                baseline.loc[dates[0], label] = .90
            _, result = execute(period, span, label, baseline)
            if period == "2026" and label in ("equal_buy_hold", "quarter_buy_hold", "510300.SH"):
                result["daily"].to_csv(OUT / f"baseline_{label}_2026.csv")
    pd.DataFrame(history).to_csv(OUT / "results.csv", index=False)
    targets.to_csv(OUT / "targets_2026.csv")
    report = {"selected": selected.name, "parameters": selected.__dict__, "candidates": len(rules),
              "training": TRAIN, "test": TEST, "rows": len(frames), "sessions": len(prices),
              "train_top": ranking[:5], "results": [row for row in history
              if row["label"] == selected.name or row["label"] in benchmarks]}
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

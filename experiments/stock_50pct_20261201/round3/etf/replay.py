import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig, FundSplit, run_funds
from quantlab.core.fund_dividends import CashDistribution

POOL = ("510300.SH", "511010.SH", "513500.SH", "513520.SH", "518880.SH")
BOND = "511010.SH"
RISK = [code for code in POOL if code != BOND]
FOLDS = {"A": ("2024-07-01", "2024-12-31"), "B": ("2025-01-01", "2025-06-30"),
         "C": ("2025-07-01", "2025-12-31")}
REQUIRED_INTERVALS = {
    "etf_absolute_trend": 99,
    "etf_vol_target": 60,
    "etf_relative_rotation": 120,
    "etf_balanced": 0,
}
MODELS = tuple(REQUIRED_INTERVALS)
SOURCE_ROOT = ROOT / "experiments" / "ifind_etf_200k_20261130"
PRICES = SOURCE_ROOT / "extended_daily.csv"
ACTION_ROOT = ROOT / "experiments" / "multiasset_etf_20261010"
DISTRIBUTIONS = ACTION_ROOT / "verified_distributions_all.json"
SPLIT_ROOT = SOURCE_ROOT / "stability_v2_60pct" / "broad_rotation_v7"
START = "2024-01-01"
TRAIN_END = "2025-12-31"
TEST_END = "2026-11-30"
INITIAL = 200_000


def physical_cut(end, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with PRICES.open(encoding="utf-8-sig", newline="") as original, (
        directory / "prices.csv"
    ).open("w", encoding="utf-8", newline="") as output:
        rows = csv.DictReader(original)
        writer = csv.DictWriter(output, fieldnames=rows.fieldnames)
        writer.writeheader()
        upper = end.replace("-", "")
        writer.writerows(row for row in rows if row["code"] in POOL and
                         "20240101" <= row["date"] <= upper)
    events = []
    for event in json.loads(DISTRIBUTIONS.read_text(encoding="utf-8-sig")):
        code = event["code"][2:] + "." + event["code"][:2]
        if code in POOL and START <= event["ex_date"] <= end:
            events.append(dict(event, code=code))
    for event in json.loads((HERE / "supplemental_distributions.json").read_text(encoding="utf-8")):
        if START <= event["ex_date"] <= end:
            events.append(event)
    split_files = [SPLIT_ROOT / "train_new_splits.json"]
    if end > TRAIN_END:
        split_files.append(SPLIT_ROOT / "validation_new_splits.json")
    splits = [event for file in split_files for event in json.loads(file.read_text(encoding="utf-8-sig"))
              if event["code"] in POOL and START <= event["date"] <= end]
    for name, records in (("distributions", events), ("splits", splits)):
        (directory / f"{name}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def load(directory):
    bars = pd.read_csv(directory / "prices.csv", parse_dates=["date"], date_format="%Y%m%d")
    panel = bars.pivot(index="date", columns="code", values=["open", "close", "volume"])
    opens, closes, volumes = (panel[field].loc[:, list(POOL)] for field in ("open", "close", "volume"))
    events = [CashDistribution(**{k: row[k] for k in CashDistribution.__annotations__})
              for row in json.loads((directory / "distributions.json").read_text(encoding="utf-8"))]
    splits = [FundSplit(row["code"], row["date"], row["ratio"])
              for row in json.loads((directory / "splits.json").read_text(encoding="utf-8"))]
    distributions = closes * 0
    split_factors = distributions + 1
    for event in events:
        distributions.loc[event.ex_date, event.code] += event.per_share
    for split in splits:
        split_factors.loc[split.effective_date, split.code] *= split.ratio
    adjusted = (closes * split_factors.cumprod()).ffill()
    returns = (closes + distributions) * split_factors.cumprod() / adjusted.shift(1) - 1
    levels = (1 + returns).cumprod()
    levels.iloc[0] = 1
    opens = opens.where(volumes.gt(0))
    return opens, closes, volumes, events, splits, returns, levels


def weights(model, date, signals):
    daily_returns, levels = signals
    offset = levels.index.get_loc(date)
    assert offset >= REQUIRED_INTERVALS[model]
    if model == "etf_balanced":
        return pd.Series([.165, .297, .165, .165, .198], index=POOL)
    if model == "etf_absolute_trend":
        gate = levels.iloc[offset][RISK].gt(levels.iloc[offset-99:offset+1][RISK].mean())
        target = gate.reindex(POOL, fill_value=False).astype(float) * .2475
        target[BOND] = .99 - target.sum()
        return target
    if model == "etf_relative_rotation":
        score = ((levels.iloc[offset] / levels.iloc[offset-60] - 1) +
                 (levels.iloc[offset] / levels.iloc[offset-120] - 1)) / 2
        leaders = score[RISK].loc[lambda x: x.gt(0)].sort_values(ascending=False, kind="stable").head(2)
        target = pd.Series(.495, index=leaders.index).reindex(POOL, fill_value=0.)
        target[BOND] = .99 - target.sum()
        return target
    covariance = daily_returns.iloc[offset-59:offset+1].cov() * 252
    inverse = 1 / np.sqrt(np.diag(covariance))
    target = inverse / inverse.sum()
    sigma = np.sqrt(target @ covariance.to_numpy() @ target)
    return pd.Series(target * min(.99, .10 / sigma), index=POOL)


def replay(data, window, model, phase, commission=5, slip_bps=5, lag=1):
    opens, closes, volumes, events, splits, *signals = data
    dates = closes.loc[window[0]:window[1]].index
    padding = closes.index[closes.index.get_loc(dates[0]) - 1]
    run_dates = dates.insert(0, padding)
    targets = pd.DataFrame(np.nan, index=run_dates, columns=POOL)
    if model == "benchmark":
        targets.loc[padding] = .198
    else:
        eligible = dates[phase::5].intersection(closes.index[REQUIRED_INTERVALS[model]:])
        for date in eligible:
            targets.loc[date] = weights(model, date, signals)
    event_range = set(run_dates.strftime("%Y-%m-%d"))
    events = [event for event in events if event.record_date in event_range]
    splits = [split for split in splits if split.effective_date in event_range]
    config = FundConfig(cost=CostModel(buy_cost=0, sell_cost=0, min_cost=commission,
                                      slippage_bps=slip_bps),
                        initial_cash=INITIAL, lag=lag, max_weight=1., gross_limit=.99,
                        participation=.001, half_drawdown=1., exit_drawdown=1.)
    limits = pd.DataFrame(.1, index=run_dates, columns=POOL)
    ledger = run_funds(opens.loc[run_dates], closes.loc[run_dates], volumes.loc[run_dates],
                       targets, limits, events, config, splits)
    nav = ledger["daily"]["nav"]
    shares = ledger["trades"]["shares"]
    assert shares.mod(100).eq(0).all()
    assert ledger["daily"]["cash"].ge(-1e-8).all()
    metrics = {"net_return": nav.iloc[-1] / INITIAL - 1,
               "max_drawdown": (nav / nav.cummax() - 1).min(),
               "trades": len(ledger["trades"]), "total_fee": ledger["trades"]["fee"].sum()}
    ledger["daily"] = ledger["daily"].iloc[1:]
    ledger["positions"] = ledger["positions"].iloc[1:]
    return metrics, ledger


def result_row(model, fold, phase, metrics, benchmark):
    return dict(model=model, fold=fold, phase=phase, net_return=metrics["net_return"],
                max_drawdown=metrics["max_drawdown"], benchmark_return=benchmark["net_return"],
                trades=metrics["trades"], total_fee=metrics["total_fee"])


def train():
    directory = HERE / "training_inputs"
    physical_cut(TRAIN_END, directory)
    data = load(directory)
    results = []
    coverage = []
    for fold, window in FOLDS.items():
        dates = data[1].loc[window[0]:window[1]].index
        coverage.append(dict(fold=fold, requested_start=window[0], requested_end=window[1],
                             first=dates[0].date(), last=dates[-1].date(), sessions=len(dates)))
        benchmark, _ = replay(data, window, "benchmark", 0)
        for model in MODELS:
            for phase in range(5):
                metrics, _ = replay(data, window, model, phase)
                results.append(result_row(model, fold, phase, metrics, benchmark))
    frame = pd.DataFrame(results)
    frame.to_csv(HERE / "summary.csv", index=False)
    pd.DataFrame(coverage).to_csv(HERE / "coverage.csv", index=False)
    medians = frame.groupby(["model", "fold"])[["net_return", "max_drawdown"]].median()
    ranking = medians.groupby("model").agg(worst_fold=("net_return", "min"),
                                          median_fold=("net_return", "median"),
                                          median_drawdown=("max_drawdown", "median")).reset_index()
    ranking = ranking.sort_values(["worst_fold", "median_fold", "median_drawdown", "model"],
                                  ascending=[False, False, False, True])
    ranking.to_csv(HERE / "ranking.csv", index=False)
    print(ranking.to_string(index=False))


def holdout(model, output):
    physical_cut(TEST_END, output / "inputs")
    data = load(output / "inputs")
    window = ("2026-01-01", TEST_END)
    scenarios = [(f"phase{p}", p, 5, 5, 1) for p in range(5)]
    scenarios += [("phase0_cost", 0, 10, 10, 1), ("phase0_delay", 0, 5, 5, 2),
                  ("phase0_cost_delay", 0, 10, 10, 2)]
    benchmark, benchmark_ledger = replay(data, window, "benchmark", 0)
    results = []
    for scenario, phase, commission, slip_bps, lag in scenarios:
        metrics, ledger = replay(data, window, model, phase, commission, slip_bps, lag)
        results.append(dict(scenario=scenario, **result_row(model, "holdout", phase, metrics, benchmark)))
        for name, table in ledger.items():
            table.to_csv(output / f"{scenario}_{name}.csv", index=name in ("daily", "positions"))
    for name, table in benchmark_ledger.items():
        table.to_csv(output / f"benchmark_{name}.csv", index=name in ("daily", "positions"))
    pd.DataFrame(results).to_csv(output / "summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    test = commands.add_parser("holdout")
    test.add_argument("--model", choices=MODELS, required=True)
    test.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train()
    else:
        lock_path = HERE.parent / "freeze.json"
        if not lock_path.is_file():
            parser.error("freeze.json must exist before holdout")
        lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
        if (lock["branch"], lock["selected"]) != ("etf", args.model):
            parser.error("holdout model must match the frozen ETF selection")
        holdout(args.model, args.output)


if __name__ == "__main__":
    main()


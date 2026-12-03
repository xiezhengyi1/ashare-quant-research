"""Round-eight sector rotation on the audited ETF archive."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ifind_etf_200k_20261130.stability_broad_data import OUT, corporate
from experiments.stock_50pct_20261201.round4.etf.replay import FOLDS, INITIAL
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig, FundSplit, run_funds
from quantlab.core.fund_dividends import CashDistribution

HERE = Path(__file__).resolve().parent
MODELS = ("primary", "control")
FORWARD = ("2026-01-05", "2026-11-30")


def load(stages):
    universe = pd.read_csv(HERE.parents[1] / "round4" / "etf" / "universe.csv")
    codes = sorted(universe.code)
    panels, events, splits = [], [], []
    for stage in stages:
        panel = pd.read_csv(OUT / f"{stage}_bars.csv", header=[0, 1], index_col=0, parse_dates=True)
        panels.append(panel.loc[:, pd.IndexSlice[:, codes]])
        actions, unmatched = corporate(stage, panel.index.strftime("%Y-%m-%d"))
        assert not [event for event in unmatched if event["code"] in codes]
        events.extend(CashDistribution(**event) for event in actions["dividends"] if event["code"] in codes)
        splits.extend(FundSplit(event["code"], event["date"], event["ratio"])
                      for event in actions["splits"] if event["code"] in codes)
    panel = pd.concat(panels).sort_index(axis=1)
    return panel, events, splits, universe


def signal_book(data, end):
    panel, events, splits, universe = data
    close = panel["close"].loc[:end]
    paid = pd.DataFrame(0., index=close.index, columns=close.columns)
    factor = pd.DataFrame(1., index=close.index, columns=close.columns)
    for event in events:
        if event.ex_date in close.index:
            paid.loc[event.ex_date, event.code] += event.per_share
    for split in splits:
        if split.effective_date in close.index:
            factor.loc[split.effective_date, split.code] = split.ratio
    cumulative = factor.cumprod()
    mark = (close * cumulative).ffill() / cumulative
    returns = np.log((mark + paid) * factor / mark.shift())
    recent = returns.rolling(21).sum()
    prior = recent.shift(21)
    seasonal = returns.rolling(63).sum()
    notional = (panel["volume"].loc[close.index] * close).where(panel["volume"].loc[close.index].gt(0))
    liquid = notional.rolling(20).median()
    liquid = liquid.where(liquid.ge(20_000_000) & seasonal.notna())
    targets = {model: pd.DataFrame(0., index=close.index, columns=close.columns) for model in MODELS}
    benchmarks = [(group, sorted(rows.code)) for (group, _), rows in universe.groupby(["group", "benchmark"])]
    for date in close.loc[FOLDS["A"][0]:].index:
        reps = {}
        for group, codes in benchmarks:
            eligible = liquid.loc[date, codes].dropna()
            if not eligible.empty:
                reps.setdefault(group, []).append(eligible.idxmax())
        strength = pd.DataFrame(
            [(group, recent.loc[date, codes].median(), prior.loc[date, codes].median(),
              seasonal.loc[date, codes].median()) for group, codes in reps.items()],
            columns=["group", "recent", "prior", "seasonal"],
        ).set_index("group")
        relative = strength["recent"] - strength["recent"].median()
        acceleration = relative - (strength["prior"] - strength["prior"].median())
        trend = strength["recent"].gt(0) & strength["seasonal"].gt(0)
        scores = {
            "primary": acceleration.loc[trend & relative.gt(0) & acceleration.gt(0)],
            "control": strength.loc[trend, "seasonal"],
        }
        for model, score in scores.items():
            leaders = score.sort_values(ascending=False, kind="stable").head(2)
            for group in leaders.index:
                code = recent.loc[date, sorted(reps[group])].idxmax()
                targets[model].loc[date, code] = .495
    return targets


def run_account(data, weights, window, phase):
    panel, events, splits, _ = data
    start, end = window
    dates = panel.loc[:end].index
    first_session = dates.searchsorted(start)
    dates = dates[first_session - 1:]
    opens, closes, volumes = (panel.loc[dates, field] for field in ("open", "close", "volume"))
    targets = pd.DataFrame(np.nan, index=dates, columns=closes.columns)
    signals = dates[1 + phase::5]
    targets.loc[signals] = weights.loc[signals]
    limits = pd.DataFrame(.10, index=dates, columns=closes.columns)
    limits[[code for code in closes if code.startswith("588")]] = .20
    cfg = FundConfig(cost=CostModel(buy_cost=0, sell_cost=0, min_cost=5, slippage_bps=5),
                     initial_cash=INITIAL, max_weight=1., gross_limit=.99, half_drawdown=1., exit_drawdown=1.)
    ledger = run_funds(opens, closes, volumes, targets, limits,
                       [event for event in events if event.record_date in dates], cfg,
                       [split for split in splits if split.effective_date in dates])
    for table in ("daily", "positions"):
        ledger[table] = ledger[table].iloc[1:]
    return ledger


def metrics(ledger):
    nav = ledger["daily"]["nav"]
    trades = ledger["trades"]
    assert nav.notna().all() and trades["shares"].mod(100).eq(0).all()
    return dict(net_return=nav.iloc[-1] / INITIAL - 1,
                max_drawdown=(nav / nav.cummax() - 1).min(),
                trades=len(trades), total_fee=trades["fee"].sum())


def run_ab():
    data = load(("train",))
    weights = signal_book(data, FOLDS["B"][1])
    rows = [
        dict(model=model, fold=fold, phase=phase,
             **metrics(run_account(data, weights[model], FOLDS[fold], phase)))
        for fold in ("A", "B") for phase in range(5) for model in MODELS
    ]
    pd.DataFrame(rows).to_csv(HERE / "ab.csv", index=False)


def run_selected(start, label):
    data = load(("train", "validation") if label == "forward" else ("train",))
    if label == "forward":
        window = FORWARD
    elif label == "c":
        window = FOLDS["C"]
    else:
        dates = data[0].loc[start:].index[:219]
        assert len(dates) == 219
        window = (start, dates[-1].strftime("%Y-%m-%d"))
    weights = signal_book(data, window[1])["primary"]
    rows = []
    for phase in range(5) if label == "c" else (0,):
        ledger = run_account(data, weights, window, phase)
        rows.append(dict(model="primary", fold=label.upper(), phase=phase, **metrics(ledger)))
        if phase == 0:
            for table, frame in ledger.items():
                frame.to_csv(HERE / f"{label}_{table}.csv", index=table in ("daily", "positions"))
    pd.DataFrame(rows).to_csv(HERE / f"{label}.csv", index=False)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("ab", "c", "continuous", "forward"))
    cli.add_argument("--start", default="2025-01-01")
    args = cli.parse_args()
    if args.stage == "ab":
        run_ab()
    else:
        run_selected(args.start, args.stage)


if __name__ == "__main__":
    main()

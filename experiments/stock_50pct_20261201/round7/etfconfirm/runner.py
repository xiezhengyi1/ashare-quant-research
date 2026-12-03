import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROUND3 = HERE.parents[1] / "round3" / "etf"
sys.path.insert(0, str(ROUND3))

from replay import BOND, INITIAL, POOL, RISK, CostModel, FundConfig, load, run_funds


MODELS = ("primary", "control")
FOLDS = {
    "A": ("2024-07-01", "2024-12-31"),
    "B": ("2025-01-01", "2025-06-30"),
    "C": ("2025-07-01", "2025-12-31"),
}
TRAIN_INPUTS = ROUND3 / "training_inputs"
CONFIG = FundConfig(
    cost=CostModel(buy_cost=0, sell_cost=0, min_cost=5, slippage_bps=5),
    initial_cash=INITIAL, lag=1, max_weight=1., gross_limit=.99,
    participation=.001, half_drawdown=1., exit_drawdown=1.,
)


def signals(levels):
    levels = levels[RISK]
    short, middle, long = (levels.gt(levels.shift(lag)).astype(int) for lag in (21, 63, 105))
    risk_weights = {"primary": (short + middle + long) * .0825, "control": middle * .2475}
    for model, weights in risk_weights.items():
        weights[BOND] = .99 - weights.sum(axis=1)
        risk_weights[model] = weights.loc[:, list(POOL)]
    return risk_weights


def account(data, weights, window, phase, sessions):
    opens, closes, volumes, events, splits, _, _ = data
    dates = closes.loc[window[0]:window[1]].index[:sessions]
    padding = closes.index[closes.index.get_loc(dates[0]) - 1]
    run_dates = dates.insert(0, padding)
    target = pd.DataFrame(np.nan, index=run_dates, columns=POOL)
    target.loc[dates[phase::5]] = weights.loc[dates[phase::5]]
    event_range = set(run_dates.strftime("%Y-%m-%d"))
    distributions = [event for event in events if event.record_date in event_range]
    effective_splits = [split for split in splits if split.effective_date in event_range]
    limits = pd.DataFrame(.1, index=run_dates, columns=POOL)
    ledger = run_funds(opens.loc[run_dates], closes.loc[run_dates], volumes.loc[run_dates],
                       target, limits, distributions, CONFIG, effective_splits)
    nav = ledger["daily"]["nav"]
    trades = ledger["trades"]
    metrics = {
        "net_return": nav.iloc[-1] / INITIAL - 1,
        "max_drawdown": (nav / nav.cummax() - 1).min(),
        "trades": len(trades),
        "total_fee": trades["fee"].sum(),
    }
    ledger["daily"] = ledger["daily"].iloc[1:]
    ledger["positions"] = ledger["positions"].iloc[1:]
    return metrics, ledger


def run(inputs, folds, models, phases, output, sessions=None, save_ledgers=False):
    data = load(inputs)
    weights = signals(data[-1])
    rows = []
    for fold, window in folds.items():
        for model in models:
            for phase in phases:
                metrics, ledger = account(data, weights[model], window, phase, sessions)
                rows.append(dict(model=model, fold=fold, phase=phase, **metrics))
                if save_ledgers:
                    for name, table in ledger.items():
                        path = output.with_name(f"{output.stem}_{fold}_{model}_{phase}_{name}.csv")
                        table.to_csv(path, index=name in ("daily", "positions"))
    pd.DataFrame(rows).to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ab")
    later = commands.add_parser("c")
    later.add_argument("--output", type=Path, required=True)
    window = commands.add_parser("window")
    window.add_argument("--inputs", type=Path, required=True)
    window.add_argument("--start", required=True)
    window.add_argument("--end", required=True)
    window.add_argument("--fold", required=True)
    window.add_argument("--sessions", type=int)
    window.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "ab":
        run(TRAIN_INPUTS, {fold: FOLDS[fold] for fold in ("A", "B")}, MODELS, range(5),
            HERE / "ab.csv")
    elif args.command == "c":
        run(TRAIN_INPUTS, {"C": FOLDS["C"]}, MODELS, range(5), args.output, save_ledgers=True)
    else:
        run(args.inputs, {args.fold: (args.start, args.end)}, ("primary",), (0,), args.output,
            sessions=args.sessions, save_ledgers=True)


if __name__ == "__main__":
    main()

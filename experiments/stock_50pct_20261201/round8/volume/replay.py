"""Replay preregistered CSI 800 price-high and volume-contraction scores."""
import argparse
from pathlib import Path

import pandas as pd

from ...round2.book import CONFIG, prepare, read_events
from ...round2.share_book import run_share_portfolio
from ...round3.stock_eval import STUDY, TRAIN
from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.io import Panel

HERE = Path(__file__).resolve().parent
TRAIN_ACTIONS = STUDY / "round2/data/dividends_2024_2025.csv"
FOLDS = {
    "A": ("2024-07-01", "2024-12-31"),
    "B": ("2025-01-01", "2025-06-30"),
    "C": ("2025-07-01", "2025-12-31"),
}
MODELS = ("primary", "control")
FRAMES = ("open_raw", "close_raw", "volume", "factor", "eligible", "upper_limit", "lower_limit")
METRICS = ("net_return", "max_drawdown")
COLUMNS = ("model", "fold", "phase", *METRICS, "trades", "total_fee")


def score(provider, market, end):
    eligible = market["eligible"]
    volume = market["volume"].where(market["volume"].gt(0))
    close = Panel(provider).load_many(
        ["close"], market="csi800_pit", codes=eligible.columns.tolist(), end=end
    )["close"]
    close = close.where(close.gt(0) & volume.notna())
    proximity = close.div(close.shift().rolling(20).max()).sub(1)
    recent_volume = volume.shift().rolling(5).mean()
    prior_volume = volume.shift(6).rolling(20).mean()
    volume_ratio = recent_volume.div(prior_volume)
    qualified = eligible & proximity.notna() & volume_ratio.notna()
    near_high = proximity.ge(-.03).astype(float) * 2
    price_rank = proximity.where(qualified).rank(axis=1, pct=True)
    volume_rank = (-volume_ratio).where(qualified).rank(axis=1, pct=True)
    return {
        "primary": near_high + (price_rank + volume_rank) / 2,
        "control": near_high + price_rank,
    }, qualified


def replay(provider, actions, windows, models, phases, save_books):
    end = max(last for _, last in windows.values())
    market, _ = prepare(provider, end)
    signals, market["eligible"] = score(provider, market, end)
    codes = market["eligible"].columns
    events, share_events = read_events(actions, codes)
    if actions.resolve() == TRAIN_ACTIONS.resolve():
        events.extend([
            CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
            CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019),
        ])
    frames = [market[key] for key in FRAMES]
    rows = []
    for fold, (first, last) in windows.items():
        predictions = pd.concat(
            {model: signals[model].loc[first:last].stack().dropna() for model in models}, axis=1
        )
        predictions.index.names = ["datetime", "instrument"]
        predictions["fold"] = fold
        dates = predictions.index.get_level_values("datetime").unique()
        assert dates.equals(market["eligible"].loc[first:last].index)
        cash = [event for event in events if first <= event.record_date <= last and event.code in codes]
        shares = [event for event in share_events if first <= event.record_date <= last]
        for model in models:
            for phase in phases:
                result = run_share_portfolio(
                    predictions, *frames, cash, model, fold, phase=phase,
                    config=CONFIG, share_distributions=shares
                )
                trades = result["trades"]
                metrics = result["metrics"]
                rows.append({
                    "model": model, "fold": fold, "phase": phase,
                    **{key: metrics[key] for key in METRICS},
                    "trades": len(trades), "total_fee": float(trades.fee.sum()),
                })
                print(f"{model} {fold} {phase}: {metrics['unresolved_held_actions']} unresolved held actions")
                if save_books:
                    output = HERE / "books" / fold / model / str(phase)
                    output.mkdir(parents=True, exist_ok=True)
                    for key in ("daily", "positions", "trades", "dividends",
                                "tax_journal", "share_journal", "unresolved_actions"):
                        result[key].to_csv(output / f"{key}.csv", index=key in ("daily", "positions"))
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, default=TRAIN)
    parser.add_argument("--actions", type=Path, default=TRAIN_ACTIONS)
    period = parser.add_mutually_exclusive_group()
    period.add_argument("--folds", choices=FOLDS, nargs="+", default=["A", "B"])
    period.add_argument("--span", metavar=("START", "END"), nargs=2)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--phases", type=int, choices=range(5), nargs="+", default=list(range(5)))
    parser.add_argument("--save-books", action="store_true")
    args = parser.parse_args()
    if args.span:
        first, last = (pd.Timestamp(day).date().isoformat() for day in args.span)
        windows = {f"{first}_{last}": (first, last)}
    else:
        windows = {fold: FOLDS[fold] for fold in args.folds}
    summary = replay(args.provider, args.actions, windows, args.models, args.phases, args.save_books)
    assert len(summary) == len(windows) * len(args.models) * len(args.phases)
    assert not summary.duplicated(["model", "fold", "phase"]).any()
    summary.to_csv(HERE / f"{''.join(windows).lower()}.csv", index=False)


if __name__ == "__main__":
    main()

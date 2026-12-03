"""Evaluate the preregistered change in implemented dividend intensity."""

import argparse
from pathlib import Path

import pandas as pd

from quantlab.core.fund_dividends import CashDistribution
from ...round2.book import CONFIG, prepare, read_events
from ...round2.share_book import run_share_portfolio
from ...round3.fundamental.score import TRAIN_EVENTS, TRAIN_PROVIDER, load_events


HERE = Path(__file__).resolve().parent
FOLDS = {
    "A": ("2024-07-01", "2024-12-31"),
    "B": ("2025-01-01", "2025-06-30"),
    "C": ("2025-07-01", "2025-12-31"),
    "CONTINUOUS": ("2025-01-01", "2025-12-31"),
    "TEST": ("2026-01-05", "2026-11-30"),
}
MODELS = ("primary", "control")
SUPPLEMENTS = (
    CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
    CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019),
)
FIELDS = ("open_raw", "close_raw", "volume", "factor", "eligible", "upper_limit", "lower_limit")


def intensity_windows(event_yield, calendar):
    observed = event_yield.shift(1, fill_value=0)
    recent = observed.rolling(90).sum()
    prior = recent.shift(90)
    return recent.reindex(calendar), prior.reindex(calendar)


def signal_frames(market, paths, supplements):
    eligible = market["eligible"]
    raw = market["close_raw"].where(
        market["close_raw"].gt(0) & market["volume"].gt(0) & market["factor"].gt(0)
    )
    days = pd.date_range(eligible.index[0], eligible.index[-1])
    yields, counts = load_events(paths, days, raw)
    for event in supplements:
        day = pd.Timestamp(event.ex_date)
        prior = raw.loc[day - pd.Timedelta(days=15): day - pd.Timedelta(days=1), event.code].dropna()
        if len(prior):
            assert counts.at[day, event.code] == 0
            yields.at[day, event.code] = event.per_share / prior.iloc[-1]
    recent, prior = intensity_windows(yields, eligible.index)
    level = recent + prior
    valid = eligible & raw.notna() & level.gt(0)
    scores = {"primary": (recent - prior).where(valid), "control": level.where(valid)}
    exposure = pd.DataFrame({
        "eligible_scores": valid.sum(axis=1),
        "both_windows_positive": (valid & recent.gt(0) & prior.gt(0)).sum(axis=1),
    })
    return scores, valid, exposure


def evaluate(folds, provider, paths, output):
    end = max(FOLDS[fold][1] for fold in folds)
    market, _ = prepare(provider, end)
    supplements = [event for event in SUPPLEMENTS if event.ex_date <= end]
    scores, market["eligible"], exposure = signal_frames(market, paths, supplements)
    distributions, shares = [], []
    for path in paths:
        cash, stock = read_events(path, market["eligible"].columns)
        distributions.extend(cash)
        shares.extend(stock)
    assert not {(row.code, row.ex_date) for row in distributions}.intersection(
        (row.code, row.ex_date) for row in supplements
    )
    distributions.extend(supplements)

    rows, covered = [], []
    for fold in folds:
        first, last = FOLDS[fold]
        dates = exposure.loc[first:last].index
        if fold == "CONTINUOUS":
            dates = dates[:219]
            assert len(dates) == 219
        first, last = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
        covered.append(exposure.loc[dates].assign(fold=fold))
        cash = [event for event in distributions if first <= event.record_date <= last]
        stock = [event for event in shares if first <= event.record_date <= last]
        primary_only = fold in ("CONTINUOUS", "TEST")
        for model in MODELS[:1] if primary_only else MODELS:
            score = scores[model].loc[dates]
            sample = score.stack().dropna()
            missing = dates.difference(sample.index.get_level_values(0))
            empty = pd.MultiIndex.from_product([missing, score.columns[:1]])
            predictions = sample.reindex(sample.index.union(empty)).to_frame(model).assign(fold=fold)
            predictions.index.names = ["datetime", "instrument"]
            for phase in range(1 if primary_only else 5):
                result = run_share_portfolio(
                    predictions, *(market[field] for field in FIELDS), cash, model, fold,
                    phase=phase, config=CONFIG, share_distributions=stock,
                )
                trades = result["trades"]
                rows.append(dict(model=model, fold=fold, phase=phase,
                                 net_return=result["metrics"]["net_return"],
                                 max_drawdown=result["metrics"]["max_drawdown"],
                                 trades=len(trades), total_fee=float(trades.fee.sum())))
                if phase == 0 and fold not in ("A", "B"):
                    for name in ("daily", "positions", "trades", "dividends", "tax_journal",
                                 "share_journal", "unresolved_actions"):
                        result[name].to_csv(output / f"{fold.lower()}_{model}_{name}.csv",
                                            index=name in ("daily", "positions"))
    stem = "".join(folds).lower()
    pd.DataFrame(rows).to_csv(output / f"{stem}.csv", index=False)
    pd.concat(covered).rename_axis("date").to_csv(output / f"{stem}_coverage.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", choices=FOLDS, default=["A", "B"])
    parser.add_argument("--provider", type=Path, default=TRAIN_PROVIDER)
    parser.add_argument("--events", type=Path, nargs="+", default=[TRAIN_EVENTS])
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate(args.folds, args.provider, args.events, args.output)


if __name__ == "__main__":
    main()

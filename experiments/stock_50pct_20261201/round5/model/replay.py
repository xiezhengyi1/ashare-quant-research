"""Fit frozen expanding-window shallow boosted trees on 2024–25 data."""
import json

import numpy as np
import pandas as pd

from ...round4.diffusion.replay import CONFIG, END, FOLDS, STUDY, TRAIN, prepare, read_events, run
from ...round2.share_book import run_share_portfolio
from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.io import Panel

from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL, BASELINE = "reversal_interaction_gbdt", "own_reversal"
FEATURES = ["shock_rank", "volatility_rank", "liquidity_rank", "market_return20", "market_breadth20"]
DECILES = [i / 10 for i in range(1, 10)]
CUTS = [DECILES] * 3 + [[-.08, -.04, -.02, 0, .02, .04, .08], [.35, .40, .45, .50, .55, .60, .65]]
LEARNING_RATE, TREE_COUNT, MIN_LEAF, MAX_DEPTH = .10, 32, 1000, 2


def inputs(market, end=END):
    panel = Panel(TRAIN)
    fields = panel.load_many(["close", "open", "amount"], market="csi800_pit", end=end)
    eligible = market["eligible"]
    active = market["volume"].gt(0)
    close = fields["close"].where(active & fields["close"].gt(0))
    returns = close.div(close.shift()).sub(1)
    market_returns = returns.where(eligible)
    median = market_returns.median(axis=1)
    residual = returns.sub(median, axis=0)
    shock = residual.rolling(3).sum()
    volatility = residual.rolling(20).std()
    liquidity = fields["amount"].rolling(20).median()
    trend = median.add(1).rolling(20).apply(np.prod, raw=True).sub(1)
    breadth = market_returns.gt(0).sum(axis=1).div(market_returns.count(axis=1)).rolling(20).mean()

    valid = eligible & shock.notna() & volatility.notna() & liquidity.notna()
    valid = valid.mul(trend.notna() & breadth.notna(), axis=0).astype(bool)
    ranks = [f.where(valid).rank(axis=1, pct=True) for f in (shock, volatility, liquidity)]
    ranks = [f.loc["2024":end].stack().dropna() for f in ranks]
    rows = pd.concat(dict(zip(FEATURES[:3], ranks)), axis=1)
    rows.index.names = ["datetime", "instrument"]
    dates = rows.index.get_level_values("datetime")
    rows[FEATURES[3]] = trend.reindex(dates).to_numpy()
    rows[FEATURES[4]] = breadth.reindex(dates).to_numpy()

    opening = fields["open"].where(active & fields["open"].gt(0))
    outcome = opening.shift(-6).div(opening.shift(-1)).sub(1)
    outcome_rank = outcome.where(valid).rank(axis=1, pct=True)
    observed = outcome_rank.loc["2024":end].stack().reindex(rows.index)
    deciles = np.searchsorted(DECILES, rows.shock_rank, side="right")
    rows["label"] = observed - observed.groupby([dates, deciles]).transform("mean")
    calendar = pd.Series(opening.index, index=opening.index)
    rows["label_start"] = calendar.shift(-1).reindex(dates).to_numpy()
    rows["label_end"] = calendar.shift(-6).reindex(dates).to_numpy()
    return rows, valid


def bin_features(frame):
    return np.column_stack(
        [np.searchsorted(cuts, frame[feature], side="right") for feature, cuts in zip(FEATURES, CUTS)]
    )


def fit_tree(x, residual, depth):
    node = {"value": float(residual.mean())}
    if depth == MAX_DEPTH:
        return node
    best = 0.
    total = residual.sum()
    parent_score = total ** 2 / len(residual)
    for column, cuts in enumerate(CUTS):
        bins = x[:, column]
        counts = np.bincount(bins, minlength=len(cuts) + 1).cumsum()[:-1]
        sums = np.bincount(bins, weights=residual, minlength=len(cuts) + 1).cumsum()[:-1]
        for threshold, (count, left_sum) in enumerate(zip(counts, sums)):
            other = len(residual) - count
            if min(count, other) < MIN_LEAF:
                continue
            gain = left_sum ** 2 / count + (total - left_sum) ** 2 / other - parent_score
            if gain > best:
                best, feature, boundary = gain, column, threshold
    if best > 0:
        left = x[:, feature] <= boundary
        node.update(feature=FEATURES[feature], threshold=CUTS[feature][boundary],
                    left=fit_tree(x[left], residual[left], depth + 1),
                    right=fit_tree(x[~left], residual[~left], depth + 1))
    return node


def tree_predict(node, x):
    if "feature" not in node:
        return np.full(len(x), node["value"])
    feature = FEATURES.index(node["feature"])
    boundary = CUTS[feature].index(node["threshold"])
    left = x[:, feature] <= boundary
    pred = np.empty(len(x))
    pred[left] = tree_predict(node["left"], x[left])
    pred[~left] = tree_predict(node["right"], x[~left])
    return pred


def fit(x, y):
    model = {"features": FEATURES, "cuts": CUTS, "learning_rate": LEARNING_RATE,
             "max_depth": MAX_DEPTH, "min_leaf": MIN_LEAF, "intercept": float(y.mean()),
             "trees": []}
    residual = y - model["intercept"]
    for _ in range(TREE_COUNT):
        tree = fit_tree(x, residual, 0)
        model["trees"].append(tree)
        residual -= LEARNING_RATE * tree_predict(tree, x)
    return model


def predict(model, x):
    pred = np.full(len(x), model["intercept"])
    for tree in model["trees"]:
        pred += model["learning_rate"] * tree_predict(tree, x)
    return pred


def fit_folds(rows, sessions):
    dates = rows.index.get_level_values("datetime")
    pieces, audits = [], []
    for fold, (first, last) in FOLDS.items():
        fold_sessions = sessions[(sessions >= first) & (sessions <= last)]
        first_session = fold_sessions[0]
        train = rows.loc[(rows.label_end < first_session) & rows.label.notna()]
        sample = rows.loc[(dates >= first) & (dates <= last), FEATURES].copy()
        assert sample.index.get_level_values("datetime").unique().equals(fold_sessions)
        training_dates = train.index.get_level_values("datetime")
        audit = {"fold": fold, "prediction_first": first_session.date().isoformat(),
                 "prediction_last": fold_sessions[-1].date().isoformat(),
                 "train_signal_first": training_dates.min().date().isoformat(),
                 "train_signal_last": training_dates.max().date().isoformat(),
                 "train_label_start_first": train.label_start.min().date().isoformat(),
                 "train_label_end_last": train.label_end.max().date().isoformat(),
                 "train_rows": len(train), "train_signals": training_dates.nunique(),
                 "prediction_rows": len(sample), "features": "|".join(FEATURES)}
        assert train.label_end.max() < first_session
        model = fit(bin_features(train), train.label.to_numpy())
        model["fit_cutoff"] = audit
        model["shock_rank_weight"] = -.20
        path = HERE / f"model_{fold}.json"
        path.write_text(json.dumps(model, indent=2), encoding="utf-8")
        frozen = json.loads(path.read_text(encoding="utf-8"))
        sample["predicted_relative_rank"] = predict(frozen, bin_features(sample))
        sample[MODEL] = frozen["shock_rank_weight"] * sample.shock_rank + sample.predicted_relative_rank
        sample[BASELINE] = -sample.shock_rank
        sample["fold"] = fold
        pieces.append(sample)
        audits.append(audit)
        print(f"{fold} fit through {audit['train_label_end_last']} ({len(train)} rows)", flush=True)
    pd.DataFrame(audits).to_csv(HERE / "fit_cutoffs.csv", index=False)
    predictions = pd.concat(pieces)
    predictions.to_pickle(HERE / "predictions.pkl")
    return predictions[[MODEL, BASELINE, "fold"]]


def main():
    market, benchmark = prepare(TRAIN, END)
    rows, valid = inputs(market)
    predictions = fit_folds(rows, market["eligible"].index)
    market["eligible"] = valid
    events, shares = read_events(STUDY / "round2/data/dividends_2024_2025.csv", valid.columns)
    supplements = [
        CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
        CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019),
    ]
    assert not {(event.code, event.ex_date) for event in supplements} & {(event.code, event.ex_date) for event in events}
    events += supplements
    summaries = [run(predictions, model, market, events, shares, benchmark, list(FOLDS),
                     HERE / "books" / model) for model in (MODEL, BASELINE)]
    summary = pd.concat(summaries, ignore_index=True)
    assert len(summary) == 30 and not summary.duplicated(["model", "fold", "phase"]).any()
    summary.to_csv(HERE / "summary.csv", index=False)
    metrics = ["net_return", "benchmark_return", "excess_return", "max_drawdown", "mean_exposure",
               "median_holdings", "trades", "total_fee", "unresolved_held_actions"]
    medians = summary.groupby(["model", "fold"], as_index=False)[metrics].median()
    medians.to_csv(HERE / "fold_medians.csv", index=False)
    print(medians.loc[medians.fold.isin(["A", "B"]), ["model", "fold", "net_return"]].to_string(index=False),
          flush=True)

    continuous = predictions.assign(fold="SINGLE")
    first = FOLDS["A"][0]
    cash = [event for event in events if first <= event.record_date <= END]
    stock = [event for event in shares if first <= event.record_date <= END]
    frames = [market[key] for key in ("open_raw", "close_raw", "volume", "factor", "eligible",
                                     "upper_limit", "lower_limit")]
    for model in (MODEL, BASELINE):
        result = run_share_portfolio(continuous, *frames, cash, model, "SINGLE", phase=0,
                                     config=CONFIG, share_distributions=stock)
        result["daily"].to_csv(HERE / f"continuous_{model}.csv")
        for key in ("positions", "trades", "dividends", "tax_journal", "share_journal", "unresolved_actions"):
            result[key].to_csv(HERE / "books" / model / f"continuous_{key}.csv", index=key == "positions")


if __name__ == "__main__":
    main()

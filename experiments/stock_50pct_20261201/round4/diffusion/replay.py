"""Replay two fixed training-only signals with the common integer-share book."""
from pathlib import Path

import numpy as np
import pandas as pd

from ...round3.stock_eval import TRAIN, STUDY, prepare, read_events, run
from ...round2.book import CONFIG
from ...round2.share_book import run_share_portfolio
from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.io import Panel

HERE = Path(__file__).resolve().parent
FOLDS = {"A": ("2024-07-01", "2024-12-31"), "B": ("2025-01-01", "2025-06-30"),
         "C": ("2025-07-01", "2025-12-31")}
END = FOLDS["C"][1]
MODELS = ["peer_diffusion", "own_reversal"]


def scores(market):
    eligible = market["eligible"]
    closing = Panel(TRAIN).load("close", market="csi800_pit", end=END)
    closing = closing.where(market["volume"].gt(0) & closing.gt(0))
    returns = closing.div(closing.shift()).sub(1)
    residual = returns.sub(returns.where(eligible).median(axis=1), axis=0)
    shock = residual.rolling(3).sum().where(eligible)
    own = shock.loc[FOLDS["A"][0]:END]
    peer = pd.DataFrame(index=own.index, columns=own.columns, dtype=float)
    groups = []
    for _, days in own.groupby(own.index.to_period("M")):
        start = eligible.index.get_loc(days.index[0])
        codes = eligible.columns[eligible.iloc[start - 1]].sort_values()
        corr = residual.iloc[start - 120:start][codes].corr(min_periods=90).to_numpy(copy=True)
        np.fill_diagonal(corr, np.nan)
        corr = np.where(corr > 0, corr, -np.inf)
        neighbors = np.argsort(-corr, axis=1, kind="stable")[:, :10]
        qualified = np.isfinite(np.take_along_axis(corr, neighbors, axis=1)).all(axis=1)
        links = neighbors[qualified]
        values = days[codes].to_numpy()[:, links]
        count = np.isfinite(values).sum(axis=2)
        peer.loc[days.index, codes[qualified]] = np.nansum(values, axis=2) / np.where(count >= 5, count, np.nan)
        groups.append(pd.DataFrame({"month_start": days.index[0],
                                    "graph_as_of": eligible.index[start - 1],
                                    "instrument": np.repeat(codes[qualified], 10),
                                    "peer": codes.to_numpy()[links.ravel()],
                                    "correlation": np.take_along_axis(corr[qualified], links, axis=1).ravel()}))
    valid = own.notna() & peer.notna()
    own_rank = own.where(valid).rank(axis=1, pct=True)
    peer_rank = peer.where(valid).rank(axis=1, pct=True)
    predictions = pd.concat({"peer_diffusion": (peer_rank - own_rank).stack(),
                             "own_reversal": -own_rank.stack()}, axis=1).dropna()
    predictions.index.names = ["datetime", "instrument"]
    dates = predictions.index.get_level_values("datetime")
    for fold, (first, last) in FOLDS.items():
        in_fold = (dates >= first) & (dates <= last)
        predictions.loc[in_fold, "fold"] = fold
        assert dates[in_fold].unique().equals(eligible.loc[first:last].index)
    pd.concat(groups, ignore_index=True).to_csv(HERE / "peer_graph.csv", index=False)
    valid.sum(axis=1).rename("eligible_scores").to_csv(HERE / "signal_coverage.csv")
    predictions.to_pickle(HERE / "scores.pkl")
    return predictions, eligible & valid.reindex(eligible.index, fill_value=False)


def main():
    market, benchmark = prepare(TRAIN, END)
    predictions, market["eligible"] = scores(market)
    events, shares = read_events(STUDY / "round2/data/dividends_2024_2025.csv", market["eligible"].columns)
    supplements = [
        CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
        CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019),
    ]
    assert not {(event.code, event.ex_date) for event in supplements} & {(event.code, event.ex_date) for event in events}
    summaries = [run(predictions, model, market, events + supplements, shares, benchmark,
                     list(FOLDS), HERE / "books" / model, main_fold="C") for model in MODELS]
    summary = pd.concat(summaries, ignore_index=True)
    assert len(summary) == 30 and not summary.duplicated(["model", "fold", "phase"]).any()
    summary.to_csv(HERE / "summary.csv", index=False)
    metrics = ["net_return", "benchmark_return", "excess_return", "max_drawdown",
               "mean_exposure", "median_holdings", "trades", "total_fee", "unresolved_held_actions"]
    medians = summary.groupby(["model", "fold"], as_index=False)[metrics].median()
    medians.to_csv(HERE / "fold_medians.csv", index=False)
    print(medians[medians.fold.isin(["A", "B"])].to_string(index=False), flush=True)

    continuous_scores = predictions.assign(fold="SINGLE")
    first = FOLDS["A"][0]
    continuous_events = [event for event in events + supplements if first <= event.record_date <= END]
    continuous_shares = [event for event in shares if first <= event.record_date <= END]
    frames = [market[key] for key in ("open_raw", "close_raw", "volume", "factor", "eligible", "upper_limit", "lower_limit")]
    for model in MODELS:
        result = run_share_portfolio(continuous_scores, *frames, continuous_events, model, "SINGLE", phase=0,
                                     config=CONFIG, share_distributions=continuous_shares)
        result["daily"][["nav"]].to_csv(HERE / f"continuous_{model}.csv")
        buys = result["trades"].loc[result["trades"].side.eq("buy"), "date"]
        print(f"{model} first buy {buys.min()}", flush=True)


if __name__ == "__main__":
    main()

"""Replay every full-length training window from cash using the original stock book."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd

from ..round2.book import CONFIG, prepare, read_events
from ..round2.share_book import run_share_portfolio
from ..round3.stock_eval import STUDY, TRAIN
from quantlab.core.fund_dividends import CashDistribution


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "round4"
MODELS = {"diffusion": ("peer_diffusion", "own_reversal"),
          "model": ("reversal_interaction_gbdt", "own_reversal")}
SESSIONS = 219


def replay(name, family, scenario="base"):
    directory = BASE / "diffusion" if family == "diffusion" else HERE / "model"
    score_file = "scores.pkl" if family == "diffusion" else "predictions.pkl"
    scores = pd.read_pickle(directory / score_file)[[name]].assign(fold="window").sort_index()
    calendar = scores.index.get_level_values("datetime").unique()
    market, _ = prepare(TRAIN, "2025-12-31")
    eligibility = scores[name].unstack().notna().reindex_like(market["eligible"]).eq(True)
    market["eligible"] = market["eligible"] & eligibility
    fields = [market[k] for k in ("open_raw", "close_raw", "volume", "factor", "eligible", "upper_limit", "lower_limit")]
    events, shares = read_events(STUDY / "round2/data/dividends_2024_2025.csv", market["eligible"].columns)
    events.extend([CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
                   CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019)])
    config = {"base": CONFIG, "double_cost": replace(CONFIG, commission=10, slippage=.001),
              "delayed": replace(CONFIG, lag=2)}[scenario]
    nav = pd.read_csv(directory / f"continuous_{name}.csv", index_col="date", parse_dates=True).nav
    assert nav.index.equals(calendar)
    previous = np.r_[200_000., nav.to_numpy()]
    reference = nav.iloc[SESSIONS-1:].to_numpy() / previous[:-SESSIONS] - 1
    if family == "diffusion":
        published = pd.read_csv(BASE / "rolling_219.csv")
        np.testing.assert_allclose(reference, published[name], atol=1e-10)
    rows = []
    for number, start in enumerate(calendar[:len(calendar) - SESSIONS + 1]):
        end = calendar[number + SESSIONS - 1]
        first, last = str(start.date()), str(end.date())
        result = run_share_portfolio(scores.loc[start:end], *fields,
                                     [e for e in events if first <= e.record_date <= last], name, "window",
                                     config=config, share_distributions=[e for e in shares if first <= e.record_date <= last])
        daily, trades = result["daily"], result["trades"]
        assert len(daily) == SESSIONS and daily.nav.iloc[0] == 200_000 and daily.cash.iloc[0] == 200_000
        assert trades.date.min() > first
        net = result["metrics"]["net_return"]
        prior = reference[number]
        if number == 0 and scenario == "base":
            np.testing.assert_allclose(net, prior, atol=1e-10)
        rows.append(dict(model=name, start=first, end=last, first_fill=trades.date.min(), net=net,
                         continuous=prior, difference=net-prior, drawdown=result["metrics"]["max_drawdown"],
                         terminal_nav=daily.nav.iloc[-1], fees=trades.fee.sum(), trades=len(trades)))
        if (number + 1) % 25 == 0:
            print(name, scenario, number + 1, "of", len(reference), flush=True)
    assert len(rows) == len(reference) == 150
    output = HERE if family == "diffusion" else HERE / "model"
    filename = f"cash_starts_{name}.csv" if scenario == "base" else f"peer_{scenario}.csv"
    pd.DataFrame(rows).to_csv(output / filename, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=MODELS, default="diffusion")
    parser.add_argument("--peer-stress", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=2) as pool:
        if args.peer_stress:
            list(pool.map(replay, repeat("peer_diffusion"), repeat("diffusion"), ("double_cost", "delayed")))
        else:
            list(pool.map(replay, MODELS[args.family], repeat(args.family)))

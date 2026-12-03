"""Isolate staggered entry effects at the original per-account capital scale."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..round2.book import CONFIG, prepare, read_events
from ..round2.share_book import run_share_portfolio
from ..round3.stock_eval import TRAIN, STUDY
from quantlab.core.fund_dividends import CashDistribution


HERE = Path(__file__).resolve().parent
NAME = "peer_diffusion"


def training_inputs():
    scores = pd.read_pickle(STUDY / "round4/diffusion/scores.pkl")[[NAME]].assign(fold="one").sort_index()
    market, _ = prepare(TRAIN, "2025-12-31")
    coverage = scores[NAME].unstack().notna().reindex_like(market["eligible"]).eq(True)
    market["eligible"] = market["eligible"] & coverage
    arrays = [market[k] for k in ("open_raw", "close_raw", "volume", "factor", "eligible", "upper_limit", "lower_limit")]
    cash, shares = read_events(STUDY / "round2/data/dividends_2024_2025.csv", arrays[0].columns)
    cash.extend([CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
                 CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019)])
    return scores, arrays, cash, shares


def ledger(inputs, start, end, phase):
    scores, arrays, cash, shares = inputs
    first, last = str(start.date()), str(end.date())
    book = run_share_portfolio(scores.loc[start:end], *arrays,
                               [a for a in cash if first <= a.record_date <= last], NAME, "one",
                               phase=phase, config=CONFIG,
                               share_distributions=[a for a in shares if first <= a.record_date <= last])
    daily = book["daily"][["nav", "market_value"]].copy()
    daily["fee"] = book["trades"].groupby("date").fee.sum().reindex(daily.index, fill_value=0)
    daily.index = pd.to_datetime(daily.index)
    assert daily.nav.iloc[0] == 200_000 and daily.fee.iloc[0] == 0
    return daily


def on_calendar(account, days):
    return account.reindex(days).fillna({"nav": 200_000., "market_value": 0., "fee": 0.})


def main():
    inputs = training_inputs()
    dates = inputs[0].index.get_level_values("datetime").unique()
    assert len(dates) == 368 and dates[-1] == pd.Timestamp("2025-12-31")
    base = pd.read_csv(STUDY / "round5/cash_starts_peer_diffusion.csv", parse_dates=["start"]).set_index("start")
    paths = []
    for offset in range(len(base) + 4):
        end = dates[min(offset+218, len(dates)-1)]
        paths.append(ledger(inputs, dates[offset], end, 0))
        if (offset+1) % 50 == 0:
            print(offset+1, "cash-start paths", flush=True)
    metrics, checks, daily_results = [], [], []
    for i, start in enumerate(dates[:len(base)]):
        days = dates[i:i+219]
        tracks = [on_calendar(paths[i+p], days) for p in range(5)]
        np.testing.assert_allclose(tracks[0].nav.iloc[-1], base.at[start, "terminal_nav"], atol=1e-6)
        total = sum(tracks) / 5
        ret = total.nav.iloc[-1]/200_000-1
        metrics.append(dict(start=start, end=days[-1], net=ret, nav=total.nav.iloc[-1],
                            drawdown=(total.nav/total.nav.cummax()-1).min(), fees=total.fee.sum(),
                            mean_exposure=(total.market_value/total.nav).mean()))
        daily_results.append(total.assign(start=start).rename_axis("date").reset_index())
        if i in (0, 75, 149):
            for p in (1, 4):
                direct = ledger(inputs, start, days[-1], p)
                diff = (direct-tracks[p]).abs().max()
                assert diff.max() < 1e-6, (start, p, diff)
                checks.append(dict(start=start, phase=p, max_nav_error=diff.nav,
                                   max_fee_error=diff.fee, max_holdings_value_error=diff.market_value))
    pd.DataFrame(metrics).to_csv(HERE / "scale_control.csv", index=False)
    pd.DataFrame(checks).to_csv(HERE / "scale_checks.csv", index=False)
    pd.concat(daily_results).to_csv(HERE / "scale_control_daily.csv.gz", index=False)


if __name__ == "__main__":
    main()

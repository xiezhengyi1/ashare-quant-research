"""Measure the market return over the same training windows and entry convention."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..round2.book import prepare
from ..round3.etf.replay import HERE as ETF, load
from ..round3.stock_eval import TRAIN
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig, run_funds


HERE = Path(__file__).resolve().parent
TICKER = "510300.SH"


if __name__ == "__main__":
    windows = pd.read_csv(HERE / "cash_starts_peer_diffusion.csv", parse_dates=["start", "end"])
    _, pool = prepare(TRAIN, "2025-12-31")
    op, cl, volume, payouts, splits, *_ = load(ETF / "training_inputs")
    rules = FundConfig(cost=CostModel(buy_cost=0., sell_cost=0., min_cost=5., slippage_bps=5.),
                       initial_cash=200_000., max_weight=1., gross_limit=.95,
                       half_drawdown=1., exit_drawdown=1.)
    rows = []
    for start, end in windows[["start", "end"]].itertuples(index=False):
        dates = cl.loc[start:end].index
        assert len(dates) == 219
        calendar = dates.insert(0, cl.index[cl.index.get_loc(start) - 1])
        target = pd.DataFrame(np.nan, index=calendar, columns=[TICKER])
        target.loc[start] = .95
        days = set(calendar.strftime("%Y-%m-%d"))
        ledger = run_funds(op.loc[calendar, [TICKER]], cl.loc[calendar, [TICKER]],
                           volume.loc[calendar, [TICKER]], target,
                           pd.DataFrame(.10, index=calendar, columns=[TICKER]),
                           [e for e in payouts if e.code == TICKER and e.record_date in days],
                           rules, [s for s in splits if s.code == TICKER and s.effective_date in days])
        tx = ledger["trades"]
        assert len(tx) <= 1 and (tx.empty or tx.iloc[0].date == str(dates[1].date()))
        nav = ledger["daily"].nav
        rows.append(dict(start=start, end=end, etf_net=nav.iloc[-1]/200_000-1,
                         etf_fees=tx.fee.sum(), etf_fills=len(tx),
                         pool_gross=pool[end]/pool[start]-1))
    pd.DataFrame(rows).to_csv(HERE / "window_benchmarks.csv", index=False)

"""Measure the effect of rebalancing against the same initial ETF purchases."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..round3.etf import replay as original
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig, run_funds


OUT = Path(__file__).resolve().parent


def matched(data, window, phase):
    opens, closes, volumes, events, splits, *signals = data
    dates = closes.loc[slice(*window)].index
    start = closes.index.get_loc(dates[0])
    calendar = dates.insert(0, closes.index[start - 1])
    plans = pd.DataFrame(np.nan, index=calendar, columns=closes.columns)
    signal_day = dates[phase]
    plans.loc[signal_day] = original.weights("etf_balanced", signal_day, signals)
    rules = FundConfig(cost=CostModel(buy_cost=0, sell_cost=0, min_cost=5, slippage_bps=5),
                       initial_cash=200_000, max_weight=1., gross_limit=.99,
                       participation=.001, half_drawdown=1., exit_drawdown=1.)
    included = set(calendar.strftime("%Y-%m-%d"))
    hold = run_funds(opens.loc[calendar], closes.loc[calendar], volumes.loc[calendar],
                     plans, pd.DataFrame(.1, index=calendar, columns=closes.columns),
                     [e for e in events if e.record_date in included], rules,
                     [s for s in splits if s.effective_date in included])
    _, active = original.replay(data, window, "etf_balanced", phase)
    first_day = str(dates[phase + 1].date())
    first = active["trades"].query("date == @first_day").reset_index(drop=True)
    assert not first.empty
    pd.testing.assert_frame_equal(first, hold["trades"].reset_index(drop=True))
    active_nav = active["daily"].nav
    passive_nav = hold["daily"].nav.iloc[1:]
    return dict(phase=phase, first_buy=first_day, rebalanced_return=active_nav.iloc[-1]/200_000-1,
                hold_return=passive_nav.iloc[-1]/200_000-1,
                difference=(active_nav.iloc[-1]-passive_nav.iloc[-1])/200_000,
                rebalanced_fees=active["trades"].fee.sum(), hold_fees=hold["trades"].fee.sum())


if __name__ == "__main__":
    training = original.load(original.HERE / "training_inputs")
    assert training[1].index.max() == pd.Timestamp("2025-12-31")
    rows = [dict(fold=fold, **matched(training, window, phase))
            for fold, window in original.FOLDS.items() for phase in range(5)]
    pd.DataFrame(rows).to_csv(OUT / "matched_etf.csv", index=False)

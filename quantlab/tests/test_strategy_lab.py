import numpy as np
import pandas as pd

from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest
from quantlab.paper.strategy_lab import build_signals, weight_function


def test_signals_and_exposure_do_not_change_when_future_is_replaced():
    rng = np.random.default_rng(20261009)
    dates = pd.bdate_range("2018-01-01", periods=500)
    prices = pd.DataFrame(np.exp(np.cumsum(rng.normal(.001, .02, (500, 3)), axis=0)), index=dates)
    market = prices.mean(axis=1)
    eligible = prices.notna()
    signals, exposure = build_signals(prices, market, eligible)
    changed = prices.copy()
    changed.iloc[400:] *= np.linspace(2, 20, 100)[:, None]
    new_signals, new_exposure = build_signals(changed, changed.mean(axis=1), eligible)
    for name in signals:
        pd.testing.assert_frame_equal(signals[name].iloc[:400], new_signals[name].iloc[:400])
    pd.testing.assert_series_equal(exposure.iloc[:400], new_exposure.iloc[:400])


def test_lag_two_uses_old_exposure_not_previous_execution_day():
    dates = pd.bdate_range("2025-01-01", periods=5)
    exposure = pd.Series([.10, .90, .80, .70, .60], index=dates)
    fn = weight_function(dates, exposure, lag=2, managed=True)
    result = fn(1, np.ones(4), np.ones(4, dtype=bool), set(), 100000)
    assert sum(result.values()) == .10


def test_cash_signal_exits_next_day_and_orders_respect_t1():
    dates = pd.bdate_range("2025-01-01", periods=6)
    close = pd.DataFrame(10., index=dates, columns=["SH600036"])
    signal = pd.DataFrame([1, 1, np.nan, np.nan, 1, 1], index=dates, columns=close.columns)
    result = run_backtest(signal, close_adj=close, open_adj=close, factor=close*0+1,
        amount=close*0+1e9, eligible=close.notna(),
        config=BacktestConfig(initial_cash=100000, spec=PortfolioSpec(max_weight=.15, rebalance_mode="target_weights"),
                              cost=CostModel(buy_cost=0, sell_cost=0, min_cost=0, slippage_bps=0)),
        weight_fn=weight_function(dates, pd.Series(.95,index=dates), 1))
    trades = result.trades
    assert trades.iloc[0].date == dates[1] and trades.iloc[0].raw_shares > 0
    assert trades.iloc[1].date == dates[3] and trades.iloc[1].raw_shares < 0
    assert result.n_holdings.loc[dates[3]] == 0
    assert not trades.duplicated(["date", "instrument"]).any()

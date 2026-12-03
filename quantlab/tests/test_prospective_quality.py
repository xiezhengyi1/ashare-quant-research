import numpy as np
import pandas as pd
from quantlab.paper.prospective_quality import frozen_weights


def test_frozen_signal_cannot_trade_old_market_data_and_exits_on_schedule():
    dates = pd.bdate_range('2026-10-09', periods=63)
    codes = ['a', 'b']
    signal = dict(decision_at='2026-10-10T14:30:00+08:00',
                  available_at='2026-10-10T14:29:00+08:00',
                  selections=[dict(symbol='a', target_weight=.13), dict(symbol='b',target_weight=.13)])
    fn = frozen_weights(dates, codes, signal)
    args = (None, np.array([True, True]), None, 100000)
    assert fn(0, *args) == {0:0.}
    assert fn(1, *args) == {0:.13, 1:.13}
    assert fn(2, *args) == {}
    assert fn(21, *args) == {0:.13, 1:.13}
    assert fn(60, *args) == {}
    assert fn(61, *args) == {0:0.}


def test_ineligible_selection_is_cash_and_is_not_replaced():
    dates = pd.bdate_range('2026-10-12', periods=3)
    signal = dict(decision_at='2026-10-10T14:30:00+08:00',
                  available_at='2026-10-10T14:29:00+08:00',
                  selections=[dict(symbol='a',target_weight=.13)])
    fn = frozen_weights(dates, ['a','b'], signal)
    assert fn(0, None, np.array([False,True]), None,100000) == {0:0.}


def test_engine_executes_after_first_post_decision_close_and_liquidates():
    from quantlab.config import CostModel, PortfolioSpec
    from quantlab.core.backtest_actions import BacktestConfig, run_backtest
    from quantlab.paper.ledger_actions import audit_ledger_actions
    dates = pd.bdate_range('2026-10-09', periods=9)
    price = pd.DataFrame({'SZ000977':[10.]*len(dates)}, index=dates)
    factor = price*0+1
    signal = dict(decision_at='2026-10-10T14:30:00+08:00',
                  available_at='2026-10-10T14:29:00+08:00',
                  selections=[dict(symbol='SZ000977',target_weight=.13)])
    config = BacktestConfig(spec=PortfolioSpec(max_weight=.15, signal_lag=1,
        deal_price='open', rebalance_mode='target_weights', participation_limit=.001),
        cost=CostModel(buy_cost=.0005,sell_cost=.0015,min_cost=5,slippage_bps=5),
        initial_cash=100000, rebalance_every=1,enforce_weight_limit=True,drawdown_limits=(.08,.10))
    result = run_backtest(price*0+1,close_adj=price,open_adj=price,factor=factor,
        amount=price*0+1e9,config=config,
        weight_fn=frozen_weights(dates,list(price.columns),signal,holding_sessions=5),share_conversions=[])
    assert result.trades.date.min() == dates[2]
    assert result.trades.date.max() == dates[7]
    assert result.weights.iloc[-1].sum() == 0
    audit_ledger_actions(result,price,factor,config.cost,[])

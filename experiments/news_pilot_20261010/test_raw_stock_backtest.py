import numpy as np
import pandas as pd
import pytest
from quantlab.config import CostModel
from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.raw_stock_backtest import RawStockConfig,run_raw_stocks

def config():
    return RawStockConfig(CostModel(buy_cost=0,sell_cost=0,min_cost=0,slippage_bps=0),
        initial_cash=10000,max_weight=.6,gross_limit=.95,participation=1.)

def test_ex_date_receivable_tax_reserve_and_sale_before_payment():
    dates=pd.to_datetime(['2026-01-02','2026-01-05','2026-01-06','2026-01-07','2026-01-08','2026-01-09'])
    prices=pd.DataFrame({'A':[10.,10.,9.,9.,9.,9.]},index=dates)
    targets=pd.DataFrame({'A':[.5,np.nan,0.,np.nan,np.nan,np.nan]},index=dates)
    event=CashDistribution('A','2026-01-05','2026-01-06','2026-01-09',1.)
    result=run_raw_stocks(prices,prices,prices*0+1e6,targets,prices*0+.1,[event],config())
    day=result['daily']
    assert result['positions'].iloc[1,0]==500
    assert day.loc['2026-01-06','gross_nav']==10000
    assert day.loc['2026-01-06','nav']==9900
    assert day.loc['2026-01-06','cash']==5000
    assert day.loc['2026-01-07','receivable']==500
    assert day.loc['2026-01-07','tax_liability']==100
    assert day.loc['2026-01-09','tax_paid']==100
    assert day.iloc[-1]['cash']==9900 and result['positions'].iloc[-1,0]==0
    # Independent closed-form reconstruction of every cash balance and NAV.
    flows=result['trades'].groupby('date').cash_change.sum().reindex(day.index,fill_value=0)
    cash=10000+flows.cumsum()+day.dividend_cash.cumsum()-day.tax_paid.cumsum()
    np.testing.assert_allclose(cash,day.cash)
    values=(result['positions']*prices).sum(axis=1).to_numpy()
    np.testing.assert_allclose(cash+values+day.receivable-day.tax_liability,day.nav)

def test_a_share_cent_limit_blocks_sell_at_rounded_lower_limit():
    dates=pd.bdate_range('2026-01-02',periods=4)
    prices=pd.DataFrame({'A':[10.05,10.05,9.05,9.06]},index=dates)
    targets=pd.DataFrame({'A':[.5,0.,np.nan,np.nan]},index=dates)
    result=run_raw_stocks(prices,prices,prices*0+1e6,targets,prices*0+.1,[],config())
    assert result['positions'].iloc[2,0]>0
    assert result['positions'].iloc[3,0]==0

def test_no_event_no_trade_preserves_initial_cash():
    dates=pd.bdate_range('2026-01-02',periods=5)
    prices=pd.DataFrame(10.,index=dates,columns=['A'])
    result=run_raw_stocks(prices,prices,prices*0+1e6,prices*0,prices*0+.1,[],config())
    assert result['daily'].nav.eq(10000).all() and result['trades'].empty

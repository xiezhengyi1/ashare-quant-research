import numpy as np
import pandas as pd
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.backtest import run_backtest as legacy
from quantlab.core.backtest_actions import run_backtest,BacktestConfig
from quantlab.core.corporate_actions import ShareConversion
from quantlab.paper.ledger_actions import audit_ledger_actions


def fixture():
    dates=pd.bdate_range('2025-01-01',periods=7)
    close=pd.DataFrame({'SH600837':[20,20,20,np.nan,np.nan,np.nan,np.nan],'SH601211':[5.]*7},index=dates)
    factor=pd.DataFrame({'SH600837':[2.]*7,'SH601211':[.25]*7},index=dates)
    event=ShareConversion('SH600837','SH601211',.5,str(dates[1].date()),str(dates[2].date()),str(dates[3].date()),str(dates[2].date()))
    cost=CostModel()
    return close,factor,event,cost


def replay(weights,events,cap=.15):
    close,factor,event,cost=fixture()
    kwargs=dict(signal=close*0+1,close_adj=close,open_adj=close,factor=factor,amount=close*0+1e8,
        config=BacktestConfig(spec=PortfolioSpec(max_weight=cap,rebalance_mode='target_weights'),cost=cost,
            initial_cash=100000,rebalance_every=20,enforce_weight_limit=True,delist_confirm_days=2),weight_fn=weights)
    result=run_backtest(**kwargs,share_conversions=[event] if events else [])
    return result,kwargs


def test_conversion_preserves_entitlement_cash_and_marked_value():
    result,_=replay(lambda *args:{0:.1},True)
    close,factor,event,cost=fixture()
    audit=audit_ledger_actions(result,close,factor,cost,[event],confirm_sessions=2)
    delivered=result.meta['share_conversions'][0]
    assert np.isclose(delivered['source_raw_entitlement'],1000)
    assert np.isclose(delivered['target_raw_entitlement'],500)
    assert np.isclose(result.nav.iloc[2],result.nav.iloc[3])
    assert np.isclose(result.cash.iloc[2],result.cash.iloc[3])
    assert result.writeoff_loss.sum()==0 and len(audit['conversions'])==1


def test_converted_and_existing_target_holdings_share_one_weight_cap():
    result,_=replay(lambda *args:{0:.1,1:.1},True)
    close,factor,event,cost=fixture()
    audit_ledger_actions(result,close,factor,cost,[event],confirm_sessions=2)
    sales=result.trades[(result.trades.date==pd.Timestamp(event.listed_date))&(result.trades.instrument=='SH601211')]
    assert len(sales)==1 and sales.adjusted_shares.iloc[0]<0
    assert result.weights.loc[pd.Timestamp(event.listed_date),'SH601211']<=.15


def test_without_events_new_engine_reproduces_legacy_exactly():
    result,kwargs=replay(lambda *args:{0:.1},False)
    original=legacy(**kwargs)
    pd.testing.assert_series_equal(result.nav,original.nav)
    pd.testing.assert_frame_equal(result.trades,original.trades)
    assert result.writeoff_loss.sum()>0

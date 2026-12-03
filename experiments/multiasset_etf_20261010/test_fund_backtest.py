import numpy as np
import pandas as pd
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig,FundSplit,run_funds
from quantlab.core.fund_dividends import CashDistribution

ZERO=CostModel(buy_cost=0,sell_cost=0,min_cost=0,slippage_bps=0,stamp_duty=0)

def test_split_preserves_nav_and_uses_split_adjusted_price_limit():
    dates=pd.bdate_range('2026-07-01',periods=4)
    close=pd.DataFrame({'A':[2.,2.,1.,1.]},index=dates)
    targets=pd.DataFrame({'A':[1.,0.,0.,0.]},index=dates)
    config=FundConfig(cost=ZERO,initial_cash=1000,max_weight=1,gross_limit=1)
    result=run_funds(close,close,close*0+1000000,targets,close*0+.10,[],config,
                     [FundSplit('A','2026-07-03',2)])
    assert result['trades'].shares.tolist()==[500,-1000]
    assert np.allclose(result['daily'].nav,1000)

def fixture(prices,plans,events=(),cost=ZERO,max_weight=1.,limits=.2):
    dates=pd.bdate_range('2026-01-15',periods=len(prices))
    columns=list(prices[0])
    close=pd.DataFrame(prices,index=dates)
    targets=pd.DataFrame(plans,index=dates,columns=columns)
    volume=close*0+1000000
    rates=close*0+limits
    result=run_funds(close,close,volume,targets,rates,events,FundConfig(cost=cost,initial_cash=1000,max_weight=max_weight,gross_limit=1.))
    return result

def test_receivable_cannot_fund_purchase_until_payment():
    prices=[{'A':10,'B':1}]*2+[{'A':9,'B':1}]*4
    plans=[{'A':1.,'B':0.}]+[{'A':.9,'B':.1}]*5
    event=CashDistribution('A','2026-01-16','2026-01-19','2026-01-21',1.)
    r=fixture(prices,plans,[event])
    assert np.allclose(r['daily'].nav,1000)
    assert r['positions'].loc['2026-01-20','B']==0
    assert r['positions'].loc['2026-01-21','B']==100
    assert r['daily'].loc['2026-01-20','receivable']==100
    assert r['daily'].loc['2026-01-21','receivable']==0
    assert r['daily'].dividend_cash.sum()==100

def test_halt_blocks_risk_exit_and_exit_reissues_without_reentry():
    prices=[{'A':10},{'A':10},{'A':8},{'A':np.nan},{'A':8},{'A':8},{'A':10}]
    r=fixture(prices,[{'A':1.}]*7)
    assert r['positions'].iloc[3,0]==100
    # Reopening still has zero prior-session capacity; exit on the next session.
    assert r['positions'].iloc[4,0]==100
    assert r['positions'].iloc[5,0]==0 and r['positions'].iloc[6,0]==0
    assert r['daily'].iloc[3].risk==2
    assert r['daily'].iloc[-1]['nav']==800

def test_explicit_fund_limits_distinguish_10_and_20_percent():
    prices=[{'A':10},{'A':11.5}]
    plans=[{'A':1.},{'A':1.}]
    # Capital is raised here so a100-share lot is affordable at the higher open.
    dates=pd.bdate_range('2026-01-15',periods=2)
    close=pd.DataFrame(prices,index=dates);targets=pd.DataFrame(plans,index=dates)
    cfg=FundConfig(cost=ZERO,initial_cash=2000,max_weight=1,gross_limit=1)
    r10=run_funds(close,close,close*0+1000000,targets,close*0+.1,[],cfg)
    r20=run_funds(close,close,close*0+1000000,targets,close*0+.2,[],cfg)
    assert len(r10['trades'])==0 and len(r20['trades'])==1

def test_future_prices_do_not_change_prior_account_path():
    prices=[{'A':1.}]*6;plans=[{'A':1.}]*6
    original=fixture(prices,plans)
    altered=fixture(prices[:4]+[{'A':2.},{'A':3.}],plans)
    pd.testing.assert_frame_equal(original['daily'].iloc[:4],altered['daily'].iloc[:4])
    pd.testing.assert_frame_equal(original['positions'].iloc[:4],altered['positions'].iloc[:4])

def test_commission_lot_affordability_and_cash_reconciliation():
    cost=CostModel(buy_cost=.0003,sell_cost=.0003,min_cost=5,slippage_bps=5,stamp_duty=0)
    r=fixture([{'A':1.}]*4,[{'A':1.},{'A':0.},{'A':0.},{'A':0.}],cost=cost)
    assert r['trades'].shares.tolist()==[900,-900]
    assert np.allclose(r['trades'].fee,[5.45,5.45])
    assert abs(r['daily'].iloc[-1]['cash']-(1000+r['trades'].cash_change.sum()))<1e-8
    assert abs(r['daily'].iloc[-1]['nav']-989.1)<1e-8

def test_default_single_fund_cap_and_prior_volume_capacity():
    dates=pd.bdate_range('2026-01-15',periods=3)
    close=pd.DataFrame({'A':[1.,1.,1.]},index=dates)
    volume=pd.DataFrame({'A':[100000.,100000.,100000.]},index=dates)
    plans=close*0+.95
    r=run_funds(close,close,volume,plans,close*0+.1,[],FundConfig(cost=ZERO,initial_cash=10000))
    assert r['positions'].A.tolist()==[0,100,200]
    r=run_funds(close,close,volume*100,plans,close*0+.1,[],FundConfig(cost=ZERO,initial_cash=10000))
    assert r['positions'].A.max()==1500

def test_buy_cap_uses_nav_after_fees():
    dates=pd.bdate_range('2026-01-15',periods=2)
    close=pd.DataFrame({'A':[1.,1.]},index=dates)
    cost=CostModel(buy_cost=.0003,sell_cost=.0003,min_cost=5,slippage_bps=5,stamp_duty=0)
    r=run_funds(close,close,close*0+10000000,close*0+.95,close*0+.1,[],FundConfig(cost=cost,initial_cash=10000))
    assert r['positions'].iloc[-1,0]==1400
    assert r['daily'].iloc[-1].exposure<=.15

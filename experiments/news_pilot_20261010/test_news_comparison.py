import json
from pathlib import Path
import pandas as pd
from quantlab.paper.news_comparison import compare

P=Path(__file__).resolve().parent
def fixture():
    protocol=json.loads((P/'forward_gate_protocol.json').read_text(encoding='utf-8'))
    dates=pd.bdate_range('2026-10-09',periods=68)
    codes=[r['symbol'] for r in protocol['selection']]
    close=pd.DataFrame(10.,index=dates,columns=codes)
    return protocol,close

def run(protocol,close,events):
    return compare(protocol,events,close,close,close*0+1,close*0+1e9,close.notna(),[])

def test_no_events_stays_cash_and_control_pays_fees():
    protocol,close=fixture()
    result=run(protocol,close,[])
    assert len(result['accounts'])==6
    for row in result['accounts']:
        if row['variant']=='news_gate':
            assert row['trades']==0 and row['net_return']==0
        else:
            assert row['trades']>0 and row['fee_cny']>0 and row['net_return']<0
        assert result['results'][row['key']].n_holdings.iloc[-1]==0

def test_positive_event_trades_after_review_and_expires():
    protocol,close=fixture()
    event=dict(event_id='synthetic',symbol=close.columns[0],baseline=False,new_information=True,
        information_kind='initial_earnings',first_seen_at='2026-10-12T08:00:00+00:00',
        reviewed_at='2026-10-12T09:00:00+00:00',source_date='2026-10-12',
        recurring_profit_low_cny=100.,recurring_yoy_low=.1)
    results=run(protocol,close,[event])['results']
    for lag in [1,2]:
        result=results[f'news_gate_cost1_lag{lag}']
        buys=result.trades[result.trades.adjusted_shares>0]
        assert pd.Timestamp(buys.date.min())==close.index[2+lag]
        assert result.n_holdings.iloc[-1]==0
        assert result.trades.fee_cny.sum()>0

def test_old_market_data_is_not_forward_performance():
    protocol,close=fixture()
    close.index=pd.bdate_range('2025-01-01',periods=len(close))
    result=run(protocol,close,[])
    assert result['status']=='awaiting_post_registration_sessions' and result['accounts']==[]

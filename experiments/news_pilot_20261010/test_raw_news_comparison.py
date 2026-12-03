import json
from pathlib import Path
import pandas as pd
from quantlab.paper.raw_news_comparison import compare_raw

def test_six_accounts_and_true_extra_day_execution():
    protocol=json.loads((Path(__file__).parent/'forward_gate_protocol.json').read_text(encoding='utf-8'))
    dates=pd.bdate_range('2026-10-09',periods=68)
    codes=[r['symbol'] for r in protocol['selection']]
    prices=pd.DataFrame(10.,index=dates,columns=codes)
    event=dict(event_id='synthetic',symbol=codes[0],baseline=False,new_information=True,
        information_kind='initial_earnings',first_seen_at='2026-10-12T08:00:00+00:00',
        reviewed_at='2026-10-12T09:00:00+00:00',source_date='2026-10-12',
        recurring_profit_low_cny=100.,recurring_yoy_low=.1)
    result=compare_raw(protocol,[event],prices,prices,prices*0+1e8,prices.notna(),prices*0+.1,[])
    assert len(result['accounts'])==6
    for lag in [1,2]:
        ledger=result['results'][f'news_gate_cost1_lag{lag}']
        buys=ledger['trades'].query('shares>0')
        assert pd.Timestamp(buys.date.min())==dates[2+lag]
        assert ledger['positions'].iloc[-1].eq(0).all()

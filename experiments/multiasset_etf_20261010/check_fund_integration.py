"""Real-data accounting fixture, not a candidate strategy performance claim."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig,run_funds
from quantlab.core.fund_dividends import CashDistribution

OUT=Path(__file__).resolve().parent

def main():
    codes=['SH510300','SH510500']
    frames={c:pd.read_csv(OUT/f'tencent_{c}_raw.csv',index_col=0,parse_dates=True) for c in codes}
    fields={k:pd.DataFrame({c:f[k] for c,f in frames.items()}) for k in ['open','close','volume_lots']}
    records=json.loads((OUT/'verified_distributions_all.json').read_text(encoding='utf-8'))
    events=[CashDistribution(**{k:r[k] for k in ['code','record_date','ex_date','payment_date','per_share']}) for r in records if r['code'] in codes]
    targets=fields['close']*np.nan
    targets.iloc[::20]=.95/7
    cost=CostModel(buy_cost=.0003,sell_cost=.0003,min_cost=5,slippage_bps=5,stamp_duty=0)
    result=run_funds(fields['open'],fields['close'],fields['volume_lots']*100,targets,fields['close']*0+.1,events,FundConfig(cost=cost))
    cash=100000.;positions={c:0 for c in codes};rights={};max_error=0.
    for i,date in enumerate(fields['close'].index):
        day=str(date.date())
        payment=sum(rights[e] for e in events if e.payment_date==day)
        cash+=payment
        for trade in result['trades'][result['trades'].date==day].itertuples():
            assert trade.price==fields['open'].loc[date,trade.code]
            assert abs(trade.shares)<=fields['volume_lots'].iloc[i-1][trade.code]*100*.001+1e-8
            if trade.shares<0:assert -trade.shares<=positions[trade.code]
            notional=abs(trade.shares)*trade.price
            expected_fee=max(5,notional*.0003)+notional*.0005
            assert abs(trade.fee-expected_fee)<1e-8
            cash-=trade.shares*trade.price+expected_fee
            positions[trade.code]+=trade.shares
        for event in events:
            if event.record_date==day:rights[event]=positions[event.code]*event.per_share
        receivable=sum(rights[e] for e in events if e.ex_date<=day<e.payment_date)
        expected_nav=cash+receivable+sum(positions[c]*fields['close'].loc[date,c] for c in codes)
        row=result['daily'].loc[day]
        errors=[abs(row.nav-expected_nav),abs(row.cash-cash),abs(row.receivable-receivable),abs(row.dividend_cash-payment)]
        max_error=max(max_error,max(errors))
        assert max(errors)<1e-7
        assert result['positions'].loc[date].to_dict()==positions
    destination=OUT/'integration_fixture';destination.mkdir(exist_ok=True)
    for name,frame in result.items():frame.to_csv(destination/f'{name}.csv')
    paths=[OUT/f'tencent_{c}_raw.csv' for c in codes]+[OUT/'verified_distributions_all.json',Path('quantlab/core/fund_backtest.py'),Path('quantlab/core/fund_dividends.py'),Path(__file__)]
    report=dict(purpose='accounting_fixture_not_strategy_selection',sessions=len(fields['close']),verified_dividend_events=len(events),trades=len(result['trades']),max_cash_nav_receivable_error=max_error,paid_dividends=float(result['daily'].dividend_cash.sum()),hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (OUT/'integration_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='hashes'}))

if __name__=='__main__':main()

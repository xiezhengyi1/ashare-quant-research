"""Chronological ETF diagnostics with all uncertain-event sensitivity retained."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig,run_funds
from quantlab.core.fund_dividends import CashDistribution

OUT=Path(__file__).resolve().parent

def signal_targets(close,events,groups,variant,start,end):
    mark=close.ffill()
    dividend=mark*0
    for e in events:
        if e.ex_date in dividend.index:dividend.loc[e.ex_date,e.code]+=e.per_share
    returns=(mark+dividend)/mark.shift(1)-1
    returns.iloc[0]=0
    total=(1+returns).cumprod()
    m63=total/total.shift(63)-1;m126=total/total.shift(126)-1
    score=(m63+m126)/2
    if variant=='risk_adjusted_momentum':score/=returns.rolling(63,min_periods=63).std()
    dates=close.loc[start:end].index
    result=pd.DataFrame(np.nan,index=dates,columns=close.columns)
    for i in range(0,len(dates),20):
        date=dates[i];result.loc[date]=0.
        if variant=='equal_weight':
            result.loc[date]=.095
            continue
        eligible=score.loc[date][(m63.loc[date]>0)&(m126.loc[date]>0)]
        ranked=sorted(eligible.index,key=lambda code:(-eligible[code],code))
        counts={g:0 for g in groups.values()};chosen=[]
        for code in ranked:
            group=groups[code]
            if counts[group]==2:continue
            chosen.append(code);counts[group]+=1
            if len(chosen)==6:break
        result.loc[date,chosen]=.15
    return result

def audit(result,close,opens,volumes,events,cost):
    cash=100000.;positions={c:0 for c in close.columns};rights={};error=0.
    for i,date in enumerate(close.index):
        day=str(date.date());payment=sum(rights[e] for e in events if e.payment_date==day);cash+=payment
        for t in result['trades'][result['trades'].date==day].itertuples():
            assert t.price==opens.loc[date,t.code]
            assert abs(t.shares)<=volumes.iloc[i-1][t.code]*.001+1e-8
            if t.shares<0:assert -t.shares<=positions[t.code]
            value=abs(t.shares)*t.price
            fee=max(cost.min_cost,value*(cost.buy_cost if t.shares>0 else cost.sell_cost))+value*cost.slippage_bps/10000
            assert abs(fee-t.fee)<1e-8
            cash-=t.shares*t.price+fee;positions[t.code]+=t.shares
        for e in events:
            if e.record_date==day:rights[e]=positions[e.code]*e.per_share
        receivable=sum(rights[e] for e in events if e.ex_date<=day<e.payment_date)
        nav=cash+receivable+sum(positions[c]*close.loc[date,c] for c in close.columns)
        row=result['daily'].loc[day]
        error=max(error,abs(row.nav-nav),abs(row.cash-cash),abs(row.receivable-receivable),abs(row.dividend_cash-payment))
        assert error<1e-6 and result['positions'].loc[date].to_dict()==positions
    return dict(max_error=error,sessions=len(close),trades=len(result['trades']))

def main():
    reg=json.loads((OUT/'strategy_registration.json').read_text())
    universe=json.loads((OUT/'universe.json').read_text(encoding='utf-8'))
    records=json.loads((OUT/'distribution_candidates.json').read_text(encoding='utf-8'))
    codes=sorted(r['code'] for r in universe['funds'])
    groups={r['code']:r['group'] for r in universe['funds']}
    sources=[OUT/f'tencent_{c}_raw.csv' for c in codes]+[OUT/'strategy_registration.json',OUT/'distribution_candidates.json',OUT/'universe.json',Path(__file__),Path('quantlab/core/fund_backtest.py'),Path('quantlab/core/fund_dividends.py')]
    with (OUT/'strategy_pre_run_manifest.json').open('x') as f:
        json.dump(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),f,indent=2)
    frames={c:pd.read_csv(OUT/f'tencent_{c}_raw.csv',index_col=0,parse_dates=True) for c in codes}
    fields={k:pd.DataFrame({c:frames[c][k] for c in codes}) for k in ['open','close','volume_lots']}
    events=[CashDistribution(code=r['code'],**e) for r in records for e in r['dividends']]
    rows=[];audits={}
    runs=OUT/'strategy_runs';runs.mkdir()
    def execute(start,end,variant,scenario,label):
        ev=[e for e in events if not(scenario['omit_unverified_dividend'] and e.code=='SH511010' and e.ex_date=='2026-09-18')]
        targets=signal_targets(fields['close'],ev,groups,variant,start,end)
        # Truncating future prices and events must preserve historical decisions.
        prefix=signal_targets(fields['close'].loc[:end],[e for e in ev if e.ex_date<=end],groups,variant,start,end)
        pd.testing.assert_frame_equal(targets,prefix)
        f={k:v.loc[start:end] for k,v in fields.items()}
        local=[e for e in ev if start<=e.record_date<=end]
        limit=f['close']*0+.1;limit['SZ159915']=.2
        # Limit metadata remains valid on halts;missing opens still prevent fills.
        limit=limit.fillna(.1)
        mult=scenario['cost'];cost=CostModel(buy_cost=.0003*mult,sell_cost=.0003*mult,min_cost=5*mult,slippage_bps=5*mult,stamp_duty=0)
        volume=f['volume_lots'].fillna(0)*100
        result=run_funds(f['open'],f['close'],volume,targets,limit,local,FundConfig(cost=cost,lag=scenario['lag']))
        key=f'{label}_{variant}_{scenario["name"]}'
        folder=runs/key;folder.mkdir()
        for name,frame in result.items():frame.to_csv(folder/f'{name}.csv')
        targets.to_csv(folder/'targets.csv')
        audits[key]=audit(result,f['close'].ffill(),f['open'],volume,local,cost)
        daily=result['daily'];nav=daily.nav
        row=dict(run=key,start=start,end=end,variant=variant,scenario=scenario['name'],net_return=float(nav.iloc[-1]/100000-1),max_drawdown=float((nav/nav.cummax()-1).min()),paused_fraction=float(daily.risk.eq(2).mean()),mean_exposure=float(daily.exposure.mean()),trades=len(result['trades']),fees=float(result['trades'].fee.sum()),dividend_cash=float(daily.dividend_cash.sum()),status='provisional_one_dividend_and_event_completeness_unverified')
        rows.append(row);print(json.dumps(row),flush=True)
    chosen=None
    for start,end in reg['windows'].items():
        for variant in reg['variants']:
            for scenario in reg['scenarios']:execute(start,end,variant,scenario,start[:4])
        if start[:4]=='2025':
            candidates=[]
            for variant in reg['variants']:
                pair=[r for r in rows if r['variant']==variant and r['scenario'] in ['base','double_cost']]
                if all(r['net_return']>0 and r['max_drawdown']>=-.15 and r['paused_fraction']<=.1 for r in pair):
                    candidates.append((min(r['net_return'] for r in pair if r['start'][:4]=='2025'),variant))
            chosen=max(candidates)[1] if candidates else None
            with (OUT/'strategy_selection_after_2025.json').open('x') as f:json.dump(dict(chosen=chosen,candidates=candidates,timestamp_utc=datetime.now(timezone.utc).isoformat()),f,indent=2)
    if chosen:
        for scenario in reg['scenarios'][:3]:execute('2024-08-01','2026-10-09',chosen,scenario,'continuous')
    pd.DataFrame(rows).to_csv(OUT/'strategy_results.csv',index=False)
    (OUT/'strategy_ledger_audits.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    print('completed',len(rows),flush=True)

if __name__=='__main__':main()

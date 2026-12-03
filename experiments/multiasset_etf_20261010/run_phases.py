"""All timing offsets for the sealed selected ETF rule, without phase selection."""
import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig,run_funds
from quantlab.core.fund_dividends import CashDistribution
from .run_strategies import OUT,signal_targets,audit

def year_returns(daily):
    values={}
    for year in [2024,2025,2026]:
        part=daily[daily.index.str.startswith(str(year))]
        if len(part)==0:continue
        earlier=daily[daily.index<str(year)+'-01-01']
        base=earlier.nav.iloc[-1] if len(earlier) else 100000
        values['return_'+str(year)]=float(part.nav.iloc[-1]/base-1)
    return values

def main():
    reg=json.loads((OUT/'phase_registration.json').read_text())
    spec=json.loads((OUT/'strategy_registration.json').read_text())
    selected=json.loads((OUT/'strategy_selection_after_2025.json').read_text())
    assert selected['chosen']==reg['variant']
    universe=json.loads((OUT/'universe.json').read_text(encoding='utf-8'))
    groups={r['code']:r['group'] for r in universe['funds']};codes=sorted(groups)
    paths=[OUT/'phase_registration.json',OUT/'strategy_registration.json',OUT/'strategy_selection_after_2025.json',Path(__file__),Path('quantlab/core/fund_backtest.py')]
    with (OUT/'phase_pre_run_manifest.json').open('x') as f:json.dump(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),f,indent=2)
    frames={c:pd.read_csv(OUT/f'tencent_{c}_raw.csv',index_col=0,parse_dates=True) for c in codes}
    fields={k:pd.DataFrame({c:frames[c][k] for c in codes}) for k in ['open','close','volume_lots']}
    records=json.loads((OUT/'distribution_candidates.json').read_text(encoding='utf-8'))
    events=[CashDistribution(code=r['code'],**e) for r in records for e in r['dividends']]
    results=[];audits={};previous=pd.read_csv(OUT/'strategy_results.csv')
    for label,(start,end) in reg['windows'].items():
        f={k:v.loc[start:end] for k,v in fields.items()};dates=f['close'].index
        local=[e for e in events if start<=e.record_date<=end]
        limits=pd.DataFrame(.1,index=dates,columns=codes);limits['SZ159915']=.2
        volume=f['volume_lots'].fillna(0)*100
        for phase in reg['phases']:
            targets=signal_targets(fields['close'],events,groups,'momentum',str(dates[phase].date()),end).reindex(dates)
            for scenario in spec['scenarios'][:3]:
                original=f'{label}_momentum_{scenario["name"]}'
                if phase==0:
                    row=previous[previous.run==original].iloc[0].to_dict()
                    daily=pd.read_csv(OUT/'strategy_runs'/original/'daily.csv',index_col=0)
                    results.append(dict(row,phase=0,window=label,**year_returns(daily)))
                    continue
                key=original+f'_phase{phase}'
                mult=scenario['cost'];cost=CostModel(buy_cost=.0003*mult,sell_cost=.0003*mult,min_cost=5*mult,slippage_bps=5*mult,stamp_duty=0)
                result=run_funds(f['open'],f['close'],volume,targets,limits,local,FundConfig(cost=cost,lag=scenario['lag']))
                audits[key]=audit(result,f['close'].ffill(),f['open'],volume,local,cost)
                folder=OUT/'strategy_runs'/key;folder.mkdir()
                for name,frame in result.items():frame.to_csv(folder/f'{name}.csv')
                daily=result['daily'];nav=daily.nav
                results.append(dict(run=key,window=label,phase=phase,scenario=scenario['name'],net_return=float(nav.iloc[-1]/100000-1),max_drawdown=float((nav/nav.cummax()-1).min()),paused_fraction=float(daily.risk.eq(2).mean()),mean_exposure=float(daily.exposure.mean()),trades=len(result['trades']),**year_returns(daily)))
            print(label,'phase',phase,'complete',flush=True)
    pd.DataFrame(results).to_csv(OUT/'phase_results.csv',index=False)
    (OUT/'phase_ledger_audits.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    print('114new accounts complete;120including6reused.')

if __name__=='__main__':main()

import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig,run_funds
from quantlab.core.fund_dividends import CashDistribution
from experiments.multiasset_etf_20261010.run_strategies import signal_targets,audit

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'multiasset_etf_20261010'

def daily_targets(close,events,groups):
    mark=close.ffill();dividend=mark*0
    for e in events:
        if e.ex_date in dividend.index:dividend.loc[e.ex_date,e.code]+=e.per_share
    returns=(mark+dividend)/mark.shift(1)-1;returns.iloc[0]=0
    index=(1+returns).cumprod()
    m63=index/index.shift(63)-1;m126=index/index.shift(126)-1
    score=(m63+m126)/2
    targets=mark*0
    for date in mark.index[126:]:
        row=score.loc[date][(m63.loc[date]>0)&(m126.loc[date]>0)]
        ranked=sorted(row.index,key=lambda c:(-row[c],c))
        counts={g:0 for g in groups.values()};chosen=[]
        for code in ranked:
            if counts[groups[code]]==2:continue
            chosen.append(code);counts[groups[code]]+=1
            if len(chosen)==6:break
        targets.loc[date,chosen]=.15
    return targets

def main():
    reg=json.loads((OUT/'registration.json').read_text())
    universe=json.loads((SOURCE/'universe.json').read_text(encoding='utf-8'))
    groups={r['code']:r['group'] for r in universe['funds']};codes=sorted(groups)
    files=[SOURCE/f'tencent_{c}_raw.csv' for c in codes]+[OUT/'registration.json',Path(__file__),SOURCE/'distribution_candidates.json',Path('quantlab/core/fund_backtest.py'),Path('quantlab/core/fund_dividends.py')]
    with (OUT/'pre_run_manifest.json').open('x') as f:json.dump(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),f,indent=2)
    frames={c:pd.read_csv(SOURCE/f'tencent_{c}_raw.csv',index_col=0,parse_dates=True) for c in codes}
    fields={k:pd.DataFrame({c:frames[c][k] for c in codes}) for k in ['open','close','volume_lots']}
    records=json.loads((SOURCE/'distribution_candidates.json').read_text(encoding='utf-8'))
    events=[CashDistribution(code=r['code'],**e) for r in records for e in r['dividends']]
    signals={}
    for omit in [False,True]:
        ev=[e for e in events if not(omit and e.code=='SH511010' and e.ex_date=='2026-09-18')]
        instant=daily_targets(fields['close'],ev,groups)
        smoothed=instant.rolling(20,min_periods=20).mean()
        cutoff='2025-12-31'
        prefix=daily_targets(fields['close'].loc[:cutoff],[e for e in ev if e.ex_date<=cutoff],groups)
        pd.testing.assert_frame_equal(prefix,instant.loc[:cutoff])
        signals[omit]=(instant,smoothed,ev)
    runs=OUT/'runs';runs.mkdir();rows=[];audits={}
    prior=pd.read_csv(SOURCE/'strategy_results.csv')
    for start,end in reg['windows'].items():
        f={k:v.loc[start:end] for k,v in fields.items()}
        limits=pd.DataFrame(.1,index=f['close'].index,columns=codes);limits['SZ159915']=.2
        for variant in reg['variants']:
            for scenario in reg['scenarios']:
                instant,smoothed,ev=signals[scenario['omit']]
                if variant=='monthly_control':targets=signal_targets(fields['close'],ev,groups,'momentum',start,end)
                else:targets=(instant if variant=='daily_instant' else smoothed).loc[start:end]
                local=[e for e in ev if start<=e.record_date<=end]
                mult=scenario['cost'];cost=CostModel(buy_cost=.0003*mult,sell_cost=.0003*mult,min_cost=5*mult,slippage_bps=5*mult,stamp_duty=0)
                volume=f['volume_lots'].fillna(0)*100
                result=run_funds(f['open'],f['close'],volume,targets,limits,local,FundConfig(cost=cost,lag=scenario['lag']))
                key=f'{start[:4]}_{variant}_{scenario["name"]}';folder=runs/key;folder.mkdir()
                for name,frame in result.items():frame.to_csv(folder/f'{name}.csv')
                targets.to_csv(folder/'targets.csv')
                audits[key]=audit(result,f['close'].ffill(),f['open'],volume,local,cost)
                nav=result['daily'].nav
                row=dict(run=key,year=start[:4],variant=variant,scenario=scenario['name'],net_return=float(nav.iloc[-1]/100000-1),max_drawdown=float((nav/nav.cummax()-1).min()),paused_fraction=float(result['daily'].risk.eq(2).mean()),mean_exposure=float(result['daily'].exposure.mean()),trades=len(result['trades']),fees=float(result['trades'].fee.sum()))
                if variant=='monthly_control':
                    reference=prior[(prior.start==start)&(prior.variant=='momentum')&(prior.scenario==scenario['name'])].iloc[0]
                    assert abs(row['net_return']-reference.net_return)<1e-10
                rows.append(row);print(json.dumps(row),flush=True)
        if start[:4]=='2025':
            candidates=[]
            for variant in ['daily_instant','stagger20']:
                selected=[r for r in rows if r['variant']==variant and r['scenario'] in ['base','double_cost']]
                if all(r['net_return']>0 and r['max_drawdown']>=-.15 and r['paused_fraction']<=.1 for r in selected):
                    candidates.append((min(r['net_return'] for r in selected if r['year']=='2025'),variant))
            with (OUT/'selection_after_2025.json').open('x') as f:json.dump(dict(chosen=max(candidates)[1] if candidates else None,candidates=candidates,timestamp_utc=datetime.now(timezone.utc).isoformat()),f,indent=2)
    pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False)
    (OUT/'ledger_audits.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    print('36accounts completed;12controls reproduce previous batch exactly.')

if __name__=='__main__':main()

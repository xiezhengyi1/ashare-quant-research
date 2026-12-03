"""Attribute saved portfolios without rerunning or changing any selection."""
import json
from pathlib import Path
import pandas as pd
from quantlab.core.io import Panel

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def main():
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    inputs=pd.read_csv(OUT/'dated_inputs.csv')
    marks={date:panel.load('close',codes=group.code.tolist(),start=date,end=date[:4]+'-09-29').iloc[-1] for date,group in inputs.groupby('cutoff')}
    rows=[];checks=[]
    for batch,filename,folder in [('initial','results.csv','runs'),('candidate','phase_results.csv','phase_runs'),('control','control_results.csv','control_runs')]:
        for run in pd.read_csv(OUT/filename).to_dict('records'):
            trades=pd.read_csv(OUT/folder/run['run']/'trades.csv')
            total=0.
            for code,group in trades.groupby('instrument'):
                shares=group.adjusted_shares.sum();price=float(marks[run['cutoff']][code]);assert pd.notna(price)
                pnl=float(group.cash_change_cny.sum()+shares*price);total+=pnl
                rows.append(dict(batch=batch,run=run['run'],cutoff=run['cutoff'],variant=run['variant'],phase=run.get('phase',0),cost=run['cost'],lag=run['lag'],code=code,net_pnl=pnl,contribution=pnl/100000,fees=float(group.fee_cny.sum())))
            error=abs(total-(run['final_nav']-100000));assert error<.01
            checks.append(dict(batch=batch,run=run['run'],error_cny=error))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'attribution_all.csv',index=False)
    (OUT/'attribution_audit.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    candidate=frame[frame.batch.eq('candidate')]
    candidate.groupby(['cutoff','code']).contribution.agg(['mean','median','min','max']).to_csv(OUT/'attribution_summary.csv')
    # Removing a contribution is an attribution diagnostic, not a tradable leave-one-out strategy.
    runs=pd.read_csv(OUT/'phase_results.csv')
    joined=candidate.merge(runs[['run','net_return']],on='run',validate='many_to_one')
    joined['return_excluding_contribution']=joined.net_return-joined.contribution
    joined.groupby(['cutoff','code']).return_excluding_contribution.agg(['mean','median','min','max',lambda x:int((x>0).sum())]).to_csv(OUT/'contribution_exclusion.csv')
    print('Attributed',len(checks),'accounts; maximum reconciliation error',max(r['error_cny'] for r in checks))
    print(candidate.groupby(['cutoff','code']).contribution.agg(['mean','median','min','max']).round(5).to_string())

if __name__=='__main__':main()

"""Post-result zero-cost diagnostic; never an investable candidate."""
import json
from datetime import datetime,timezone
import pandas as pd
from quantlab.config import CostModel
from quantlab.core.fund_backtest import FundConfig,run_funds
from quantlab.core.fund_dividends import CashDistribution
from experiments.multiasset_etf_20261010.run_strategies import audit
from .run import OUT,SOURCE

def main():
    with (OUT/'cost_ablation_registration.json').open('x') as f:
        json.dump(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),purpose='posthoc mechanism check,no investable claims',variants=['daily_instant','stagger20'],years=[2025,2026],change='zero commission,minfee,slippage;all prices,targets,risk rules unchanged;changed fills/risk states are allowed and reported'),f,indent=2)
    groups=json.loads((SOURCE/'universe.json').read_text(encoding='utf-8'))['funds'];codes=sorted(r['code'] for r in groups)
    frames={c:pd.read_csv(SOURCE/f'tencent_{c}_raw.csv',index_col=0,parse_dates=True) for c in codes}
    fields={k:pd.DataFrame({c:frames[c][k] for c in codes}) for k in ['open','close','volume_lots']}
    records=json.loads((SOURCE/'distribution_candidates.json').read_text(encoding='utf-8'))
    events=[CashDistribution(code=r['code'],**e) for r in records for e in r['dividends']]
    cost=CostModel(buy_cost=0,sell_cost=0,min_cost=0,slippage_bps=0,stamp_duty=0)
    rows=[]
    for year in [2025,2026]:
        for variant in ['daily_instant','stagger20']:
            targets=pd.read_csv(OUT/'runs'/f'{year}_{variant}_base'/'targets.csv',index_col=0,parse_dates=True)
            f={k:v.loc[targets.index] for k,v in fields.items()}
            start=str(targets.index[0].date());end=str(targets.index[-1].date())
            local=[e for e in events if start<=e.record_date<=end]
            rates=pd.DataFrame(.1,index=targets.index,columns=codes);rates['SZ159915']=.2
            volume=f['volume_lots'].fillna(0)*100
            result=run_funds(f['open'],f['close'],volume,targets,rates,local,FundConfig(cost=cost))
            checked=audit(result,f['close'].ffill(),f['open'],volume,local,cost)
            folder=OUT/'runs'/f'{year}_{variant}_zero_cost_diagnostic';folder.mkdir()
            for name,frame in result.items():frame.to_csv(folder/f'{name}.csv')
            nav=result['daily'].nav
            rows.append(dict(year=year,variant=variant,net_return=float(nav.iloc[-1]/100000-1),max_drawdown=float((nav/nav.cummax()-1).min()),paused_fraction=float(result['daily'].risk.eq(2).mean()),audit_error=checked['max_error']))
    pd.DataFrame(rows).to_csv(OUT/'cost_ablation_results.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()

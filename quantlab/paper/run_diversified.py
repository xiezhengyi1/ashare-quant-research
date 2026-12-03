"""Portfolio mechanism tests with frozen nonlinear score files."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.io import Panel
from quantlab.core.backtest import BacktestConfig,run_backtest
from quantlab.paper.diversify import select_uncorrelated
from quantlab.paper.recent_replay import verify

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/correlation_portfolio_20261010'


def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
    (OUT/'runs').mkdir()
    source=ROOT/reg['prediction_source'];z=np.load(source)
    dates=pd.DatetimeIndex(z['dates']);codes=z['codes'].tolist()
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    f={field:panel.load(field,codes=codes,start='2024-01-01',end=dates[-1]) for field in ('close','open','factor','volume')}
    amount=f['close']*f['volume']*100;raw=f['close']/f['factor']
    returns=f['close'].pct_change(fill_method=None)
    mask=panel.instruments('univ_liquid300').mask(f['close'].index,codes)
    market=panel.load('close',codes=['SH000300'],start='2024-01-01',end=dates[-1])['SH000300']
    budget_series=(.10/(market.pct_change(fill_method=None).rolling(60,min_periods=60).std()*np.sqrt(243))).clip(upper=.95)
    old_provenance=json.loads((source.parent/'provenance.json').read_text())
    for path,sha in old_provenance['sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha
    paths=[source,Path(__file__),OUT/'registration.json',ROOT/'quantlab/paper/diversify.py',panel.root/'features/sh000300/close.day.bin']
    save('provenance.json',{'sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        'source_inputs_verified':len(old_provenance['sha256']),'source_provenance_sha256':hashlib.sha256((source.parent/'provenance.json').read_bytes()).hexdigest()})
    rows=[];audits={};baseline_errors={}
    for name in reg['heads']:
        score=pd.DataFrame(z[name],index=dates,columns=codes)
        for variant in reg['variants']:
            for scenario in reg['scenarios']:
                cost,lag=scenario['cost'],scenario['lag'];decisions=[]
                def weights(i,s,e,held,nav):
                    day=dates[i+1-lag]
                    budget=float(budget_series.loc[day]) if variant=='correlation_cap_vol60' else .95
                    affordable=raw.loc[day].to_numpy()*100<=nav*budget/12
                    candidates=np.flatnonzero(e&np.isfinite(s)&affordable)
                    ordered=candidates[np.argsort(-s[candidates],kind='stable')]
                    if not len(ordered):return {0:0.0}
                    history=returns.loc[:day].tail(120).iloc[:,ordered]
                    correlation=history.corr(min_periods=80).to_numpy()
                    initial=list(range(min(12,len(ordered))))
                    positions=initial if variant=='baseline' else select_uncorrelated(range(len(ordered)),correlation)
                    selected=ordered[positions]
                    upper=correlation[np.ix_(positions,positions)][np.triu_indices(len(positions),1)]
                    before=correlation[np.ix_(initial,initial)][np.triu_indices(len(initial),1)]
                    decisions.append({'signal_date':str(day.date()),'execution_date':str(dates[i+1].date()),
                        'history_last_date':str(history.index[-1].date()),'stocks':[codes[k] for k in selected],
                        'max_pair_correlation':float(np.nanmax(upper)) if len(upper) else None,
                        'initial_max_pair_correlation':float(np.nanmax(before)) if len(before) else None,
                        'gross_budget':budget})
                    denominator=len(selected) if variant=='baseline' else 12
                    return {int(k):min(.15,budget/denominator) for k in selected}
                cfg=BacktestConfig(spec=PortfolioSpec(top_k=12,max_weight=.15,signal_lag=lag,deal_price='open',risk_degree=.95,
                    rebalance_mode='target_weights',participation_limit=.001),
                    cost=CostModel(buy_cost=.0005*cost,sell_cost=.0015*cost,min_cost=5*cost,slippage_bps=5*cost),
                    initial_cash=100000,rebalance_every=20,enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
                result=run_backtest(score,close_adj=f['close'],open_adj=f['open'],factor=f['factor'],amount=amount,
                    eligible=mask,config=cfg,weight_fn=weights)
                key=f'{name}_{variant}_cost{cost}_lag{lag}';folder=OUT/'runs'/key;folder.mkdir()
                audits[key]=verify(result,f['close'].ffill(),cost)
                if variant=='baseline':
                    prior=pd.read_csv(source.parent/'runs'/f'{name}_cost{cost}_lag{lag}'/'daily.csv',index_col=0,parse_dates=True)
                    error=float((prior.nav-result.nav).abs().max());assert error<.01
                    baseline_errors[key]=error
                else:
                    for decision in decisions:
                        assert decision['history_last_date']<=decision['signal_date']<decision['execution_date']
                        if decision['max_pair_correlation'] is not None:assert decision['max_pair_correlation']<=.65+1e-12
                result.trades.to_csv(folder/'trades.csv',index=False)
                pd.DataFrame({'nav':result.nav,'cash':result.cash,'returns':result.returns,'risk':result.drawdown_state,
                    'exposure':result.weights.sum(axis=1)}).to_csv(folder/'daily.csv')
                save(f'runs/{key}/decisions.json',decisions)
                annual=result.returns.groupby(result.returns.index.year).apply(lambda s:float((1+s).prod()-1)).to_dict()
                row={'run':key,'head':name,'variant':variant,'cost':cost,'lag':lag,'net_return':float(result.nav.iloc[-1]/100000-1),
                    'drawdown':float((result.nav/result.nav.cummax()-1).min()),'annual':annual,
                    'pause_fraction':float(result.drawdown_state.eq(2).mean()),'mean_exposure':float(result.weights.sum(axis=1).mean()),
                    'trades':len(result.trades),'fees':float(result.trades.fee_cny.sum())}
                rows.append(row)
                with (OUT/'trials.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
    assert len(rows)==reg['total_accounts']
    save('results.json',rows);save('verification.json',{'account_audits':audits,'baseline_reproduction':baseline_errors})
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)


if __name__=='__main__':main()

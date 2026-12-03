"""Re-run the frozen all-phase experiment with documented share conversion."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.io import Panel
from quantlab.core.backtest_actions import BacktestConfig,run_backtest
from quantlab.core.corporate_actions import ShareConversion
from quantlab.paper.diversify import select_uncorrelated
from quantlab.paper.rebalance_phase import on_phase
from quantlab.paper.ledger_actions import audit_ledger_actions

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/merger_corrected_20261010'


def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
    conversions=[ShareConversion(**event) for event in reg['share_conversions']]
    prior_root=ROOT/'experiments/rebalance_robustness_20261010'
    affected={row['run'] for row in json.loads((prior_root/'corporate_action_affected.json').read_text())['affected_accounts']}
    (OUT/'runs').mkdir()
    source=ROOT/reg['frozen_predictions'];z=np.load(source)
    dates=pd.DatetimeIndex(z['dates']);codes=z['codes'].tolist()
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    f={field:panel.load(field,codes=codes,start='2024-01-01',end=dates[-1]) for field in ('close','open','factor','volume')}
    raw=f['close']/f['factor'];amount=f['close']*f['volume']*100
    returns=f['close'].pct_change(fill_method=None)
    mask=panel.instruments('univ_liquid300').mask(f['close'].index,codes)
    original=json.loads((source.parent/'provenance.json').read_text())
    for name,h in original['sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    save('provenance.json',{'source_inputs_verified':len(original['sha256']),
        'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,Path(__file__),OUT/'registration.json',ROOT/'quantlab/paper/rebalance_phase.py',ROOT/'quantlab/paper/diversify.py',ROOT/'quantlab/core/backtest_actions.py',ROOT/'quantlab/core/corporate_actions.py',ROOT/'quantlab/paper/ledger_actions.py']}})
    rows=[];audits={};baseline={};correlation_cache={}
    for name in reg['heads']:
        score=pd.DataFrame(z[name],index=dates,columns=codes)
        for phase in reg['phases']:
            for scenario in reg['scenarios']:
                cost,lag=scenario['cost'],scenario['lag'];scheduled_dates=[]
                def weights(i,s,e,held,nav):
                    day=dates[i+1-lag]
                    candidates=np.flatnonzero(e&np.isfinite(s)&(raw.loc[day].to_numpy()*100<=nav*.95/12))
                    ordered=candidates[np.argsort(-s[candidates],kind='stable')]
                    if not len(ordered):return {0:0.0}
                    # Cache keys include the exact signal date and eligible ordered universe.
                    key=(day,tuple(ordered))
                    if key not in correlation_cache:
                        history=returns.loc[:day].tail(120).iloc[:,ordered]
                        correlation_cache[key]=history.corr(min_periods=80).to_numpy()
                    correlation=correlation_cache[key]
                    chosen=ordered[select_uncorrelated(range(len(ordered)),correlation)]
                    scheduled_dates.append({'signal_date':str(day.date()),'execution_date':str(dates[i+1].date())})
                    return {int(j):.95/12 for j in chosen}
                cfg=BacktestConfig(spec=PortfolioSpec(top_k=12,max_weight=.15,signal_lag=lag,deal_price='open',risk_degree=.95,
                    rebalance_mode='target_weights',participation_limit=.001),
                    cost=CostModel(buy_cost=.0005*cost,sell_cost=.0015*cost,min_cost=5*cost,slippage_bps=5*cost),
                    initial_cash=100000,rebalance_every=1,enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
                result=run_backtest(score,close_adj=f['close'],open_adj=f['open'],factor=f['factor'],amount=amount,
                    eligible=mask,config=cfg,weight_fn=on_phase(weights,phase,lag),share_conversions=conversions)
                key=f'{name}_phase{phase}_cost{cost}_lag{lag}';folder=OUT/'runs'/key;folder.mkdir()
                audits[key]=audit_ledger_actions(result,f['close'],f['factor'],cfg.cost,conversions)
                for d in scheduled_dates:
                    assert dates.get_loc(pd.Timestamp(d['signal_date']))%20==phase
                    assert d['signal_date']<d['execution_date']
                prior=pd.read_csv(prior_root/'runs'/key/'daily.csv',index_col=0,parse_dates=True)
                err=float((result.nav-prior.nav).abs().max())
                if key not in affected:
                    assert err<.01 and not result.meta['share_conversions']
                    baseline[key]=err
                else:
                    assert len(result.meta['share_conversions'])==1
                    assert not any(e['stock']=='SH600837' for e in audits[key]['writeoffs'])
                save(f'runs/{key}/corporate_actions.json',result.meta['share_conversions'])
                result.trades.to_csv(folder/'trades.csv',index=False)
                pd.DataFrame({'nav':result.nav,'cash':result.cash,'returns':result.returns,'risk':result.drawdown_state,
                    'exposure':result.weights.sum(axis=1),'writeoff':result.writeoff_loss}).to_csv(folder/'daily.csv')
                save(f'runs/{key}/schedule.json',scheduled_dates)
                annual=result.returns.groupby(result.returns.index.year).apply(lambda s:float((1+s).prod()-1)).to_dict()
                row={'run':key,'head':name,'phase':phase,'cost':cost,'lag':lag,'net_return':float(result.nav.iloc[-1]/100000-1),
                    'drawdown':float((result.nav/result.nav.cummax()-1).min()),'return2025':annual[2025],'return2026':annual[2026],
                    'pause_fraction':float(result.drawdown_state.eq(2).mean()),'trades':len(result.trades),'fees':float(result.trades.fee_cny.sum()),'writeoff':float(result.writeoff_loss.sum()),
                    'affected':key in affected,'old_final_nav':float(prior.nav.iloc[-1]),'corrected_final_nav':float(result.nav.iloc[-1]),'max_nav_change':err}
                rows.append(row)
                with (OUT/'trials.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row)+'\n')
            print(f'{len(rows)}/120 completed {name} phase{phase}',flush=True)
        correlation_cache.clear()
    assert len(rows)==120
    table=pd.DataFrame(rows);table.to_csv(OUT/'comparison.csv',index=False)
    assert len(baseline)==113
    save('verification.json',{'accounts':audits,'unaffected_reproduction':baseline})
    summary=[]
    for (head,cost,lag),g in table.groupby(['head','cost','lag']):
        summary.append({'head':head,'cost':int(cost),'lag':int(lag),'median_return':float(g.net_return.median()),
            'worst_return':float(g.net_return.min()),'best_return':float(g.net_return.max()),
            'median_2026':float(g.return2026.median()),'positive_2026_phases':int(g.return2026.gt(0).sum()),
            'both_years_positive_phases':int((g.return2025.gt(0)&g.return2026.gt(0)).sum()),'phases':len(g)})
    save('summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()

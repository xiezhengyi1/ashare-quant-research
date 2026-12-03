import hashlib,json
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.io import Panel
from quantlab.core.backtest_reentry import BacktestConfig,run_backtest
from quantlab.core.bounded_reentry import BoundedReentry
from quantlab.paper.rebalance_phase import on_phase
from quantlab.paper.ledger_actions import audit_ledger_actions

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]

def trend_gate(close):
    returns=close.ffill().pct_change(fill_method=None)
    returns.iloc[0]=0
    index=(1+returns.mean(axis=1)).cumprod()
    return (index>index.rolling(63,min_periods=63).mean()).rolling(5,min_periods=5).sum().eq(5)

def main():
    reg=json.loads((OUT/'registration.json').read_text())
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    prepared={};inputs=[OUT/'registration.json',Path(__file__),ROOT/'quantlab/core/backtest_reentry.py',ROOT/'quantlab/core/bounded_reentry.py',ROOT/'quantlab/core/backtest_actions.py',ROOT/'quantlab/paper/rebalance_phase.py',ROOT/'quantlab/paper/ledger_actions.py']
    for cutoff,end in reg['windows'].items():
        source=OUT.parent/('cashflow_2024_20261010' if cutoff[:4]=='2024' else 'value_cashflow_20261010')
        universe=source if cutoff[:4]=='2024' else OUT.parent/'historical_quality_20261010'
        rows=json.loads((universe/'registration.json').read_text(encoding='utf-8'))['rows']
        codes=[r['code'] for r in rows if r['cutoff']==cutoff]
        chosen=json.loads((source/'selections.json').read_text(encoding='utf-8'))[cutoff+'_cashflow_yield']
        f={k:panel.load(k,codes=codes,start=cutoff,end=end) for k in ['close','open','factor','volume']}
        prices=panel.load('close',codes=[r['code'] for r in chosen],end=end)
        pos=prices.index.get_loc(pd.Timestamp(cutoff));assert pos>=250
        prices=prices.iloc[pos-250:]
        gate=trend_gate(prices)
        pd.testing.assert_series_equal(trend_gate(prices.iloc[:-20]),gate.iloc[:-20])
        previous=pd.read_csv(source/('results.csv' if cutoff[:4]=='2024' else 'phase_results.csv'))
        prepared[cutoff]=(f,codes,chosen,gate.loc[cutoff:end],previous)
        inputs.extend([universe/'registration.json',source/'selections.json',universe/'original_records.json'])
        for code in codes:inputs.extend(panel.directory_of(code)/(k+'.day.bin') for k in f)
    with (OUT/'pre_run_manifest.json').open('x') as stream:json.dump({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},stream,indent=2)
    runs=OUT/'runs';runs.mkdir();results=[];audits={};event_checks=[]
    for cutoff,end in reg['windows'].items():
        f,codes,chosen,gate,previous=prepared[cutoff];dates=f['close'].index
        assert str(dates[-1].date())==end
        targets={codes.index(r['code']):r['weight'] for r in chosen}
        eligible=panel.instruments('stocks').mask(dates,codes)
        for variant,phase,scenario in product(reg['variants'],reg['phases'],reg['scenarios']):
            mult=scenario['cost'];lag=scenario['lag']
            cost=CostModel(buy_cost=.0005*mult,sell_cost=.0015*mult,min_cost=5*mult,slippage_bps=5*mult)
            config=BacktestConfig(spec=PortfolioSpec(top_k=7,max_weight=.15,signal_lag=lag,deal_price='open',risk_degree=.95,rebalance_mode='target_weights',participation_limit=.001),cost=cost,initial_cash=100000,rebalance_every=1,enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
            def weights(i,s,e,held,nav):return {j:w if e[j] else 0. for j,w in targets.items()}
            policy=BoundedReentry() if variant=='bounded_reentry' else None
            result=run_backtest(f['close']*0+1,close_adj=f['close'],open_adj=f['open'],factor=f['factor'],amount=f['close']*f['volume']*100,eligible=eligible,config=config,weight_fn=on_phase(weights,phase,lag),share_conversions=[],risk_policy=policy,recovery_gate=gate)
            key=f'{cutoff}_{variant}_p{phase}_cost{mult}_lag{lag}';folder=runs/key;folder.mkdir()
            audits[key]=audit_ledger_actions(result,f['close'],f['factor'],cost,[])
            assert result.writeoff_loss.sum()==0
            result.trades.to_csv(folder/'trades.csv',index=False)
            pd.DataFrame(dict(nav=result.nav,cash=result.cash,risk=result.drawdown_state,drawdown=result.decision_drawdown,exposure=result.weights.sum(axis=1),holdings=result.n_holdings)).to_csv(folder/'daily.csv')
            (folder/'events.json').write_text(json.dumps(result.meta['resume_events'],indent=2),encoding='utf-8')
            row=dict(run=key,cutoff=cutoff,end=end,variant=variant,phase=phase,cost=mult,lag=lag,net_return=float(result.nav.iloc[-1]/100000-1),max_drawdown=float((result.nav/result.nav.cummax()-1).min()),paused_fraction=float(result.drawdown_state.eq(2).mean()),trades=len(result.trades),resume_events=len(result.meta['resume_events']),permanent_global_stop=result.meta['permanent_global_stop'])
            if policy is None:
                old=previous[(previous.cutoff==cutoff)&(previous.end==end)&(previous.variant=='cashflow_yield')&(previous.phase==phase)&(previous.cost==mult)&(previous.lag==lag)].iloc[0]
                assert abs(row['net_return']-old.net_return)<1e-10
            else:
                peak=pd.concat([pd.Series([100000.]),result.nav.reset_index(drop=True)]).cummax().iloc[:-1].to_numpy()
                nav=pd.concat([pd.Series([100000.]),result.nav.reset_index(drop=True)]).iloc[:-1].to_numpy()
                assert np.allclose(result.decision_drawdown.to_numpy(),1-nav/peak,atol=1e-10)
                for event in policy.events:
                    i=event['resume_index'];start=event['flat_index']
                    assert i-start>=20 and gate.iloc[i-lag]
                    assert result.n_holdings.iloc[start-1:i].eq(0).all()
                    assert abs(event['whole_account_peak']-peak[i])<1e-5
                event_checks.append(dict(run=key,resumes=len(policy.events),whole_account_peak_and_flat_gate_verified=True))
            results.append(row)
        print(cutoff,'120accounts completed',flush=True)
    pd.DataFrame(results).to_csv(OUT/'results.csv',index=False)
    (OUT/'ledger_audits.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    (OUT/'recovery_audits.json').write_text(json.dumps(event_checks,indent=2),encoding='utf-8')
    print('360accounts completed;180baseline reproductions and180recovery path audits passed.',flush=True)

if __name__=='__main__':main()

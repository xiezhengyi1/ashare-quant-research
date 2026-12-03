"""Registered value/cashflow pilot; retain every scenario and reproduce quality control."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.io import Panel
from quantlab.core.backtest_actions import BacktestConfig,run_backtest
from quantlab.paper.rebalance_phase import on_phase
from quantlab.paper.ledger_actions import audit_ledger_actions

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]

def save(path,obj):
    (OUT/path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    protocol=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
    source=OUT.parent/'historical_quality_20261010'
    reg=json.loads((source/'registration.json').read_text(encoding='utf-8'))
    previous=pd.read_csv(source/'results.csv')
    selections=json.loads((OUT/'selections.json').read_text(encoding='utf-8'))
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    runs=OUT/'runs';runs.mkdir()
    inputs=[OUT/'registration.json',OUT/'selections.json',OUT/'dated_inputs.csv',OUT/'prepare.py',Path(__file__),source/'original_records.json',source/'registration.json',source/'selections.json',ROOT/'quantlab/core/backtest_actions.py',ROOT/'quantlab/paper/rebalance_phase.py',ROOT/'quantlab/paper/ledger_actions.py']+list((OUT/'raw').glob('*.json'))
    for code in sorted({r['code'] for r in reg['rows']}):
        inputs.extend(panel.directory_of(code)/(field+'.day.bin') for field in ['close','open','factor','volume'])
    with (OUT/'pre_run_manifest.json').open('x') as stream:
        json.dump({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},stream,indent=2)
    rows=[];audits={};hashes={}
    for cutoff,end in protocol['windows'].items():
        codes=[r['code'] for r in reg['rows'] if r['cutoff']==cutoff]
        f={k:panel.load(k,codes=codes,start=cutoff,end=end) for k in ['close','open','factor','volume']}
        dates=f['close'].index
        assert str(dates[0].date())==cutoff and str(dates[-1].date())==end
        amount=f['close']*f['volume']*100
        eligible=panel.instruments('stocks').mask(dates,codes)
        signal=f['close']*0+1
        for code in codes:
            for field in f:
                path=panel.directory_of(code)/(field+'.day.bin')
                hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        for variant in protocol['variants']:
            chosen=selections[cutoff+'_'+variant]
            targets={codes.index(r['code']):r['weight'] for r in chosen}
            for scenario in protocol['scenarios']:
                multiplier=scenario['cost'];lag=scenario['lag']
                cost=CostModel(buy_cost=.0005*multiplier,sell_cost=.0015*multiplier,
                    min_cost=5*multiplier,slippage_bps=5*multiplier)
                cfg=BacktestConfig(spec=PortfolioSpec(top_k=7,max_weight=.15,signal_lag=lag,
                    deal_price='open',risk_degree=.95,rebalance_mode='target_weights',participation_limit=.001),
                    cost=cost,initial_cash=100000,rebalance_every=1,enforce_weight_limit=True,
                    drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
                def weights(i,s,e,held,nav):return {j:w if e[j] else 0. for j,w in targets.items()}
                result=run_backtest(signal,close_adj=f['close'],open_adj=f['open'],factor=f['factor'],amount=amount,
                    eligible=eligible,config=cfg,weight_fn=on_phase(weights,0,lag),share_conversions=[])
                key=f'{cutoff}_{variant}_cost{multiplier}_lag{lag}'
                folder=runs/key;folder.mkdir()
                audit=audit_ledger_actions(result,f['close'],f['factor'],cost,[])
                audits[key]=audit
                assert result.writeoff_loss.sum()==0
                assert result.trades.empty or result.trades.date.min()>dates[0]
                result.trades.to_csv(folder/'trades.csv',index=False)
                pd.DataFrame(dict(nav=result.nav,cash=result.cash,returns=result.returns,risk=result.drawdown_state,
                    exposure=result.weights.sum(axis=1))).to_csv(folder/'daily.csv')
                result.weights.to_csv(folder/'weights.csv')
                row=dict(run=key,cutoff=cutoff,end=end,variant=variant,cost=multiplier,lag=lag,
                    net_return=float(result.nav.iloc[-1]/100000-1),max_drawdown=float((result.nav/result.nav.cummax()-1).min()),
                    final_nav=float(result.nav.iloc[-1]),trades=len(result.trades),fees=float(result.trades.fee_cny.sum()),
                    paused_fraction=float(result.drawdown_state.eq(2).mean()),mean_exposure=float(result.weights.sum(axis=1).mean()),
                    source_finance='original_annual_current_year_column',validation_status='diagnostic_pending_full_trade_status_audit')
                if variant=='quality_control':
                    old=previous[(previous.cutoff==cutoff)&(previous.variant=='quality')&(previous.cost==multiplier)&(previous.lag==lag)].iloc[0]
                    assert abs(row['net_return']-old.net_return)<1e-10
                rows.append(row);print(json.dumps(row),flush=True)
        if cutoff=='2025-05-30':
            scores=[]
            for variant in ['cashflow_yield','earnings_yield','value_quality']:
                pair=[r for r in rows if r['cutoff']==cutoff and r['variant']==variant and r['lag']==1]
                if all(r['net_return']>0 and r['max_drawdown']>=-.15 and r['paused_fraction']<=.1 for r in pair):
                    scores.append((min(r['net_return'] for r in pair),variant))
            selection=dict(chosen=max(scores)[1] if scores else None,candidates=scores,
                based_only_on='2025 rows above,2026 simulation has not run',rows=rows.copy())
            with (OUT/'selection_after_2025.json').open('x',encoding='utf-8') as stream:json.dump(selection,stream,indent=2)
    pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False)
    save('ledger_audits.json',audits)
    paths=[Path(__file__),OUT/'registration.json',OUT/'selections.json',source/'original_records.json',
        ROOT/'quantlab/core/backtest_actions.py',ROOT/'quantlab/paper/rebalance_phase.py',ROOT/'quantlab/paper/ledger_actions.py']
    for path in paths:hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    save('backtest_provenance.json',hashes)
    print('Completed24 diagnostic accounts, all independent ledgers reconciled.',flush=True)

if __name__=='__main__':main()

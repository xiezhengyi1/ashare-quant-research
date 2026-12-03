"""Audit all weekly decision offsets without changing original candidate rules."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.io import Panel
from quantlab.core.backtest_actions import BacktestConfig, run_backtest
from quantlab.paper.ledger_actions import audit_ledger_actions
from .run import OUT, ROOT, SOURCE

def main():
    reg=json.loads((OUT/'phase_registration.json').read_text())
    selected=json.loads((SOURCE/'selections.json').read_text(encoding='utf-8'))
    paths=[Path(__file__),OUT/'phase_registration.json',OUT/'registration.json',OUT/'results.csv',SOURCE/'selections.json']
    with (OUT/'phase_pre_run_manifest.json').open('x') as stream:
        json.dump(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),stream,indent=2)
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    original=pd.read_csv(OUT/'results.csv')
    rows=original[(original.basket=='liquidity_control')&original.overlay.isin(reg['overlays'])].assign(phase=0).to_dict('records')
    audits={}
    for cutoff,end in reg['windows'].items():
        codes=sorted({r['code'] for b in ['quality','liquidity_control'] for r in selected[cutoff+'_'+b]})
        f={k:panel.load(k,codes=codes,start=cutoff,end=end) for k in ['close','open','factor','volume']}
        dates=f['close'].index
        eligible=panel.instruments('stocks').mask(dates,codes)
        targets={codes.index(r['code']):r['weight'] for r in selected[cutoff+'_liquidity_control']}
        for overlay in reg['overlays']:
            signals=pd.read_csv(OUT/f'signals_{cutoff}_{overlay}.csv',index_col=0,parse_dates=True)
            assert signals.index.equals(dates) and signals.columns.tolist()==codes
            exposures=signals.to_numpy()
            for phase in [1,2,3,4]:
                for scenario in reg['scenarios']:
                    mult,lag=scenario['cost'],scenario['lag']
                    cost=CostModel(buy_cost=.0005*mult,sell_cost=.0015*mult,min_cost=5*mult,slippage_bps=5*mult)
                    cfg=BacktestConfig(spec=PortfolioSpec(top_k=7,max_weight=.15,signal_lag=lag,deal_price='open',risk_degree=.95,rebalance_mode='target_weights',participation_limit=.001),cost=cost,initial_cash=100000,rebalance_every=1,enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
                    def weights(previous,scores,e,held,nav):
                        t=previous+1-lag
                        if t%5!=phase:
                            return {}
                        return {j:w*exposures[t,j] if e[j] else 0. for j,w in targets.items()}
                    result=run_backtest(f['close']*0+1,close_adj=f['close'],open_adj=f['open'],factor=f['factor'],amount=f['close']*f['volume']*100,eligible=eligible,config=cfg,weight_fn=weights,share_conversions=[])
                    key=f'{cutoff}_liquidity_control_{overlay}_cost{mult}_lag{lag}_phase{phase}'
                    folder=OUT/'runs'/key
                    folder.mkdir()
                    audits[key]=audit_ledger_actions(result,f['close'],f['factor'],cost,[])
                    assert result.writeoff_loss.sum()==0
                    assert result.trades.empty or result.trades.date.min()>=dates[phase+lag]
                    result.trades.to_csv(folder/'trades.csv',index=False)
                    pd.DataFrame(dict(nav=result.nav,cash=result.cash,risk=result.drawdown_state,exposure=result.weights.sum(axis=1))).to_csv(folder/'daily.csv')
                    rows.append(dict(run=key,cutoff=cutoff,basket='liquidity_control',overlay=overlay,cost=mult,lag=lag,phase=phase,net_return=float(result.nav.iloc[-1]/100000-1),max_drawdown=float((result.nav/result.nav.cummax()-1).min()),trades=len(result.trades),fees=float(result.trades.fee_cny.sum()),mean_exposure=float(result.weights.sum(axis=1).mean()),paused_fraction=float(result.drawdown_state.eq(2).mean())))
    pd.DataFrame(rows).to_csv(OUT/'phase_results.csv',index=False)
    (OUT/'phase_ledger_audits.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    print('Completed48 additional accounts,60 including reused phase0.')
    print(pd.DataFrame(rows).groupby(['cutoff','overlay']).net_return.agg(['min','median','max']).to_string())

if __name__=='__main__':
    main()

"""Predeclared trend overlays on frozen baskets, with matched turnover control."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.io import Panel
from quantlab.core.backtest_actions import BacktestConfig, run_backtest
from quantlab.paper.ledger_actions import audit_ledger_actions

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCE = ROOT / 'experiments/historical_quality_20261010'

def multipliers(close, market):
    means = {n: close.rolling(n, min_periods=n).mean() for n in (20,60,120)}
    market_mean = market.rolling(120, min_periods=120).mean()
    signals = {n: (close > means[n]).astype(float).where(means[n].notna()) for n in means}
    m = (market > market_mean).astype(float).where(market_mean.notna())
    return dict(always=close*0+1,
        market120=pd.DataFrame(np.repeat(m.to_numpy()[:,None],len(close.columns),axis=1), index=close.index, columns=close.columns),
        individual120=signals[120], individual_ensemble=sum(signals.values())/3)

def save(name, obj):
    (OUT / name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    reg = json.loads((OUT/'registration.json').read_text())
    selected = json.loads((SOURCE/'selections.json').read_text(encoding='utf-8'))
    panel = Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    hashes = {}
    for path in [OUT/'registration.json',Path(__file__), SOURCE/'selections.json',ROOT/'quantlab/core/backtest_actions.py',ROOT/'quantlab/paper/ledger_actions.py']:
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    with (OUT/'pre_run_manifest.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),hashes=hashes),stream,indent=2)
    (OUT/'runs').mkdir()
    rows, audits, causal_checks = [], {}, []
    for cutoff,end in reg['windows'].items():
        codes = sorted({r['code'] for b in reg['baskets'] for r in selected[cutoff+'_'+b]})
        f = {k:panel.load(k,codes=codes,start=cutoff,end=end) for k in ['close','open','factor','volume']}
        dates = f['close'].index
        history = panel.load('close',codes=codes,start='2024-01-01',end=end)
        market = panel.load('close',codes=['SH000300'],start='2024-01-01',end=end)['SH000300']
        assert history.index.equals(market.index)
        masks = multipliers(history,market)
        # A real-data prefix check: appending the future must not change past decisions.
        for split in [cutoff,str(dates[len(dates)//2].date())]:
            prefix = multipliers(history.loc[:split],market.loc[:split])
            for name in reg['overlays']:
                pd.testing.assert_frame_equal(prefix[name],masks[name].loc[:split])
        causal_checks.append(dict(cutoff=cutoff,prefix_invariance=True))
        for name in masks:
            masks[name]=masks[name].loc[dates]
            assert np.isfinite(masks[name].to_numpy()).all()
            masks[name].to_csv(OUT/f'signals_{cutoff}_{name}.csv')
        eligible = panel.instruments('stocks').mask(dates,codes)
        for code in codes+['SH000300']:
            for field in (['close'] if code=='SH000300' else list(f)):
                path=panel.directory_of(code)/(field+'.day.bin')
                hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        for basket in reg['baskets']:
            targets={codes.index(r['code']):r['weight'] for r in selected[cutoff+'_'+basket]}
            for overlay in reg['overlays']:
                exposures=masks[overlay].to_numpy()
                for scenario in reg['scenarios']:
                    cost_scale,lag=scenario['cost'],scenario['lag']
                    cost=CostModel(buy_cost=.0005*cost_scale,sell_cost=.0015*cost_scale,min_cost=5*cost_scale,slippage_bps=5*cost_scale)
                    cfg=BacktestConfig(spec=PortfolioSpec(top_k=7,max_weight=.15,signal_lag=lag,deal_price='open',risk_degree=.95,rebalance_mode='target_weights',participation_limit=.001),cost=cost,initial_cash=100000,rebalance_every=1,enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
                    decisions=[]
                    def weights(previous,scores,e,held,nav):
                        t=previous+1-lag
                        if t%5:
                            return {}
                        decisions.append(dict(signal_date=str(dates[t].date()),execution_date=str(dates[previous+1].date())))
                        return {j:w*exposures[t,j] if e[j] else 0. for j,w in targets.items()}
                    result=run_backtest(f['close']*0+1,close_adj=f['close'],open_adj=f['open'],factor=f['factor'],amount=f['close']*f['volume']*100,eligible=eligible,config=cfg,weight_fn=weights,share_conversions=[])
                    key=f'{cutoff}_{basket}_{overlay}_cost{cost_scale}_lag{lag}'
                    folder=OUT/'runs'/key
                    folder.mkdir()
                    audits[key]=audit_ledger_actions(result,f['close'],f['factor'],cost,[])
                    assert result.writeoff_loss.sum()==0
                    assert all(d['signal_date']<d['execution_date'] for d in decisions)
                    result.trades.to_csv(folder/'trades.csv',index=False)
                    pd.DataFrame(dict(nav=result.nav,cash=result.cash,risk=result.drawdown_state,exposure=result.weights.sum(axis=1))).to_csv(folder/'daily.csv')
                    pd.DataFrame(decisions).to_csv(folder/'decisions.csv',index=False)
                    row=dict(run=key,cutoff=cutoff,basket=basket,overlay=overlay,cost=cost_scale,lag=lag,net_return=float(result.nav.iloc[-1]/100000-1),max_drawdown=float((result.nav/result.nav.cummax()-1).min()),trades=len(result.trades),fees=float(result.trades.fee_cny.sum()),mean_exposure=float(result.weights.sum(axis=1).mean()),paused_fraction=float(result.drawdown_state.eq(2).mean()))
                    rows.append(row)
                    print(json.dumps(row),flush=True)
        if cutoff=='2025-05-30':
            candidates=[]
            for overlay in reg['overlays']:
                pair=[r for r in rows if r['basket']=='quality' and r['overlay']==overlay and r['lag']==1]
                if all(r['net_return']>0 and r['max_drawdown']>=-.15 for r in pair):
                    candidates.append((min(r['net_return'] for r in pair),overlay))
            with (OUT/'selection_after_2025.json').open('x') as stream:
                json.dump(dict(chosen=max(candidates)[1] if candidates else None,candidates=candidates,timestamp_utc=datetime.now(timezone.utc).isoformat()),stream,indent=2)
    pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False)
    save('ledger_audits.json',audits)
    save('causality_checks.json',causal_checks)
    save('provenance.json',hashes)
    print('Completed48 diagnostic accounts;no real orders.',flush=True)

if __name__=='__main__':
    main()

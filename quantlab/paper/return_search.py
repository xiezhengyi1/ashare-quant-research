"""Finite return search with chronological selection and frozen execution costs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest
from quantlab.core.io import Panel
from quantlab.paper.strategy_lab import build_signals
from quantlab.paper.recent_replay import verify

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/return_search_20261010'


def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def candidates(close, market, eligible):
    signals, exposure=build_signals(close,market,eligible)
    returns=close.pct_change(fill_method=None)
    for n in (20,60,120):
        momentum=close/close.shift(n)-1
        volatility=returns.rolling(n,min_periods=n).std()
        signals[f'momentum{n}']=momentum.where(momentum>0)
        signals[f'lowvol{n}']=-volatility
        signals[f'blend{n}']=momentum.where(eligible).rank(axis=1,pct=True)-volatility.where(eligible).rank(axis=1,pct=True)
    for n in (5,10,20):
        signals[f'reversal{n}']=-(close/close.shift(n)-1)
    return {name:s.where(eligible) for name,s in signals.items()},exposure


def main():
    reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
    (OUT/'runs').mkdir()
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    calendar=panel.calendar[(panel.calendar>='2024-01-01')&(panel.calendar<='2026-09-29')]
    pool=panel.instruments('univ_liquid300')
    codes=[c for c in pool.codes() if c.startswith(('SH60','SZ00'))]
    mask=pool.mask(calendar,codes)
    codes=[c for c in codes if mask.loc['2026-01-01':,c].any()]
    eligible=mask[codes]
    frames={f:panel.load(f,codes=codes,start=calendar[0],end=calendar[-1]) for f in ('close','open','factor','volume')}
    market=panel.load('close',codes=['SH000300'],start=calendar[0],end=calendar[-1])['SH000300']
    amount=frames['close']*frames['volume']*100
    signals,exposure=candidates(frames['close'],market,eligible)
    assert set(signals)==set(reg['candidates'])
    # Confirm prefix invariance for every candidate using a price perturbation.
    altered=frames['close'].copy(); altered.loc['2026-07-01':]*=3
    altered_market=market.copy(); altered_market.loc['2026-07-01':]*=2
    changed,_=candidates(altered,altered_market,eligible)
    for name in signals:
        pd.testing.assert_frame_equal(signals[name].loc[:'2026-06-30'],changed[name].loc[:'2026-06-30'])
    signals[reg['control']]=amount.rolling(60,min_periods=60).median().where(eligible)
    paths=[panel.root/'calendars/day.txt',panel.root/'instruments/univ_liquid300.txt',panel.root/'features/sh000300/close.day.bin',Path(__file__),OUT/'registration.json',ROOT/'quantlab/core/backtest.py',ROOT/'quantlab/paper/strategy_lab.py']
    paths += [panel.root/'features'/c.lower()/f'{f}.day.bin' for c in codes for f in frames]
    save('provenance.json',{'codes':codes,'causality_check_passed':True,'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
    print(f'Loaded {len(codes)} names, {len(calendar)} dates',flush=True)
    rows=[];audit={}
    def replay(name,phase,cost=1,lag=1):
        start,end=reg['selection_period'] if phase=='selection' else reg['evaluation_period']
        dates=calendar[(calendar>=start)&(calendar<=end)]
        def weights(i,scores,e,held,nav):
            selected=np.flatnonzero(e&np.isfinite(scores))
            selected=selected[np.argsort(-scores[selected],kind='stable')][:7]
            if not len(selected):
                return {0:0.0}
            budget=float(exposure.loc[dates[i+1-lag]]) if name=='vol_managed_trend' else .95
            if not np.isfinite(budget):
                return {0:0.0}
            return {int(j):min(.15,budget/len(selected)) for j in selected}
        cfg=BacktestConfig(spec=PortfolioSpec(top_k=7,max_weight=.15,signal_lag=lag,deal_price='open',
            risk_degree=.95,rebalance_mode='target_weights',participation_limit=.001),
            cost=CostModel(buy_cost=.0005*cost,sell_cost=.0015*cost,min_cost=5*cost,slippage_bps=5*cost),
            initial_cash=100000,rebalance_every=20,enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
        result=run_backtest(signals[name].loc[dates],close_adj=frames['close'],open_adj=frames['open'],
            factor=frames['factor'],amount=amount,eligible=eligible,config=cfg,weight_fn=weights)
        key=f'{phase}_{name}_cost{cost}_lag{lag}'
        # Suspended holdings retain the last observed mark; execution uses unfilled prices.
        audit[key]=verify(result,frames['close'].ffill(),cost)
        dest=OUT/'runs'/key;dest.mkdir()
        result.trades.to_csv(dest/'trades.csv',index=False)
        pd.DataFrame({'nav':result.nav,'cash':result.cash,'returns':result.returns,'risk':result.drawdown_state,
            'exposure':result.weights.sum(axis=1)}).to_csv(dest/'daily.csv')
        row={'run':key,'phase':phase,'strategy':name,'cost':cost,'lag':lag,'return':float(result.nav.iloc[-1]/100000-1),
            'nav':float(result.nav.iloc[-1]),'drawdown':float((result.nav/result.nav.cummax()-1).min()),
            'trades':len(result.trades),'fees':float(result.trades.fee_cny.sum()),
            'paused_fraction':float(result.drawdown_state.eq(2).mean()),'mean_exposure':float(result.weights.sum(axis=1).mean())}
        rows.append(row)
        with (OUT/'trials.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print(f'{len(rows)}/31 {key} {row["return"]:.2%}',flush=True)
        return row
    selection=[replay(n,'selection') for n in reg['candidates']]
    replay(reg['control'],'selection')
    selected=sorted(selection,key=lambda r:(-r['return'],r['strategy']))[:3]
    save('selection.json',{'ranked_top3':selected,'chosen_before_evaluation':True})
    for name in [r['strategy'] for r in selected]+[reg['control']]:
        for scenario in reg['cost_scenarios']:replay(name,'evaluation',scenario['cost'],scenario['lag'])
    assert len(rows)==31
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
    save('verification.json',audit)


if __name__=='__main__':main()

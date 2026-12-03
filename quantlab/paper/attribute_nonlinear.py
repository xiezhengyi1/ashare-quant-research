"""Descriptive P&L attribution of frozen predictions; not a causal alpha claim."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.core.io import Panel
from experiments.research_restart.ml_features import forward_open_return

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'experiments/nonlinear_profit_20261010'
OUT=ROOT/'experiments/loss_attribution_20261010'


def main():
    OUT.mkdir()
    predictions=np.load(SOURCE/'predictions.npz')
    dates=pd.DatetimeIndex(predictions['dates']);codes=predictions['codes'].tolist()
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    f={field:panel.load(field,codes=codes,start='2024-01-01',end='2026-09-29') for field in ('close','open','factor')}
    close=f['close'].reindex(dates).ffill()
    # Match the frozen engine's numerical price representation for exact ledger attribution.
    close=close.astype(np.float32).astype(float)
    market=panel.load('close',codes=['SH000300','SH000905','SH000852'],start='2024-12-31',end=dates[-1])
    market_return=market.pct_change(fill_method=None).reindex(dates)
    mask=panel.instruments('univ_liquid300').mask(f['open'].index,codes)
    labels=forward_open_return(f['open'],mask).reindex(dates)
    diagnostics=[];summaries=[]
    for name in ['ridge504','tree7','tree15','profit_selector']:
        directory=SOURCE/'runs'/f'{name}_cost1_lag1'
        daily=pd.read_csv(directory/'daily.csv',index_col=0,parse_dates=True)
        trades=pd.read_csv(directory/'trades.csv',parse_dates=['date'])
        delta=trades.pivot(index='date',columns='instrument',values='adjusted_shares').reindex(index=dates,columns=codes).fillna(0)
        held=delta.cumsum().shift(1).fillna(0)
        price_change=close.diff().fillna(0)
        holding_pnl=held*price_change
        execution_pnl=pd.DataFrame(0.,index=dates,columns=codes)
        for trade in trades.itertuples():
            execution_pnl.loc[trade.date,trade.instrument]=trade.adjusted_shares*close.loc[trade.date,trade.instrument]+trade.cash_change_cny
        pnl=holding_pnl+execution_pnl
        observed=daily.nav.diff();observed.iloc[0]=daily.nav.iloc[0]-100000
        error=float((pnl.sum(axis=1)-observed).abs().max());assert error<.01
        contributions=pnl.loc['2026':].sum().sort_values()
        contributions[contributions!=0].to_csv(OUT/f'{name}_2026_stock_pnl.csv',header=['pnl_cny'])
        proxy=daily.exposure.shift(1).fillna(0)*market_return['SH000300']
        for year in [2025,2026]:
            chosen=daily.index.year==year
            summaries.append({'head':name,'year':year,'net_pnl_cny':float(observed[chosen].sum()),
                'net_return':float((1+daily.returns[chosen]).prod()-1),
                'market_returns':{c:float((1+market_return.loc[chosen,c]).prod()-1) for c in market},
                'exposure_scaled_CSI300_proxy':float((1+proxy[chosen]).prod()-1),
                'fees_cny':float(trades.loc[trades.date.dt.year==year,'fee_cny'].sum()),
                'active_days':int((daily.exposure[chosen]>.01).sum()),'pnl_reconciliation_max_error':error})
        score=pd.DataFrame(predictions[name],index=dates,columns=codes)
        top=score.rank(axis=1,ascending=False,method='first').le(12)
        eligible=score.notna()
        top_return=labels.where(top).mean(axis=1)
        pool_return=labels.where(eligible).mean(axis=1)
        rank_ic=score.where(labels.notna()).rank(axis=1).corrwith(labels.where(eligible).rank(axis=1),axis=1)
        for year in [2025,2026]:
            m=dates.year==year
            diagnostics.append({'head':name,'year':year,'mean_rank_ic':float(rank_ic[m].mean()),
                'top12_mean_20day_gross_return':float(top_return[m].mean()),
                'eligible_mean_20day_gross_return':float(pool_return[m].mean()),
                'top12_minus_eligible':float((top_return-pool_return)[m].mean()),
                'label_days':int(top_return[m].notna().sum())})
    # Read-only cross-provider price check, independent of prediction performance.
    vendor=pd.read_csv(ROOT/'experiments/recent_paper_20261010/daily_input.csv',parse_dates=['date'])
    spot={}
    for code in sorted(vendor.symbol.unique()):
        local=f['close'][code]/f['factor'][code]
        reference=vendor.loc[vendor.symbol==code].set_index('date').close
        both=pd.concat([local.rename('local'),reference.rename('vendor')],axis=1).dropna()
        spot[code]={'rows':len(both),'max_abs_price_difference':float((both.local-both.vendor).abs().max())}
    result={'accounts':summaries,'prediction_diagnostics':diagnostics,'ifind_spot_check':spot,
        'limitations':['CSI300 exposure proxy is not a fitted beta or causal attribution',
            '20-day returns overlap and are gross, daily signal portfolios are not executable account returns',
            'No industry-neutral attribution without historical sector data',
            'Cross-provider check covers four stocks only, not all 1151 names']}
    (OUT/'attribution.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

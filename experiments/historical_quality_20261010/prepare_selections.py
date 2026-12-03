import json
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.core.io import Panel

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
original=pd.DataFrame(json.loads((OUT/'original_records.json').read_text(encoding='utf-8')))
universe=pd.DataFrame(reg['rows'])
panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
selections={};rankings=[]
for cutoff in reg['cutoff_dates']:
    frame=original[original.cutoff.eq(cutoff)].merge(universe[universe.cutoff.eq(cutoff)],on=['cutoff','symbol'],validate='one_to_one')
    frame=frame[~frame.industry.isin(['银行','非银金融'])].copy()
    close=panel.load('close',codes=frame.code.tolist(),end=cutoff).tail(61)
    frame['volatility']=close.pct_change(fill_method=None).iloc[1:].std().reindex(frame.code).to_numpy()
    valid=frame[['roe','cfo','net_profit']].gt(0).all(axis=1)
    q=frame.loc[valid].copy()
    q['quality']=(2*q.roe.rank(pct=True)+(q.cfo/q.net_profit).clip(upper=2).rank(pct=True))/3
    q['quality_lowvol']=.5*q.quality.rank(pct=True)+.5*(-q.volatility).rank(pct=True)
    frame['liquidity_control']=-frame['rank']
    for variant in ['quality','quality_lowvol','liquidity_control']:
        ranked=(frame if variant=='liquidity_control' else q).sort_values([variant,'symbol'],ascending=[False,True])
        sectors={};chosen=[]
        for _,r in ranked.iterrows():
            if sectors.get(r.industry,0)>=2:continue
            chosen.append(dict(symbol=r.symbol,code=r.code,name=r['name'],industry=r.industry,score=float(r[variant]),weight=.95/7))
            sectors[r.industry]=sectors.get(r.industry,0)+1
            if len(chosen)==7:break
        selections[cutoff+'_'+variant]=chosen
        for _,r in ranked.iterrows():rankings.append(dict(cutoff=cutoff,variant=variant,symbol=r.symbol,score=float(r[variant]),industry=r.industry,volatility=float(r.volatility)))
with (OUT/'selections.json').open('x',encoding='utf-8') as f:json.dump(selections,f,ensure_ascii=False,indent=2)
pd.DataFrame(rankings).to_csv(OUT/'score_rankings.csv',index=False,encoding='utf-8-sig')
print(json.dumps({k:[r['symbol'] for r in v] for k,v in selections.items()},indent=2))

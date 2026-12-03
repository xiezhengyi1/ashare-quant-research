import json
from pathlib import Path
import pandas as pd
from experiments.value_cashflow_20261010.prepare import number

OUT=Path(__file__).resolve().parent

def main():
    reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
    original=pd.DataFrame(json.loads((OUT/'original_records.json').read_text(encoding='utf-8')))
    rows=[]
    for path in sorted((OUT/'caps_raw').glob('*.json')):
        doc=json.loads(path.read_text(encoding='utf-8'));data=doc['payload']['data']
        assert data['indicators_params']['总市值（总股本算）']['交易日期']=='20240531'
        assert data['indicators_params']['总市值（总股本算）']['单位'].strip()=='元'
        lines=[[x.strip() for x in l.strip('|').split('|')] for l in data['answer'].strip().splitlines()]
        assert lines[0]==['证券代码','证券简称','总市值（总股本算）（单位：元）']
        assert len(lines[2:])==len(doc['symbols']) and {l[0] for l in lines[2:]}==set(doc['symbols'])
        for r in lines[2:]:rows.append(dict(symbol=r[0],market_cap_cny=number(r[2])))
    caps=pd.DataFrame(rows);assert len(caps)==30 and (caps.market_cap_cny>0).all()
    frame=original.merge(caps,on='symbol',validate='one_to_one').merge(pd.DataFrame(reg['rows']),on=['symbol','cutoff'],validate='one_to_one')
    frame=frame[~frame.industry.isin(['银行','非银金融'])].copy()
    frame['cashflow_yield']=frame.cfo/frame.market_cap_cny
    frame['liquidity_control']=-frame['rank']
    valid=frame[frame[['roe','cfo','net_profit']].gt(0).all(axis=1)].copy()
    valid['quality_control']=(2*valid.roe.rank(pct=True)+(valid.cfo/valid.net_profit).clip(upper=2).rank(pct=True))/3
    selections={};rankings=[]
    for variant in reg['variants']:
        ranked=(frame if variant=='liquidity_control' else valid).sort_values([variant,'symbol'],ascending=[False,True])
        counts={};chosen=[]
        for _,r in ranked.iterrows():
            if counts.get(r.industry,0)==2:continue
            chosen.append(dict(symbol=r.symbol,code=r.code,name=r['name'],industry=r.industry,weight=.95/7,score=float(r[variant])))
            counts[r.industry]=counts.get(r.industry,0)+1
            if len(chosen)==7:break
        selections['2024-05-31_'+variant]=chosen
        for _,r in ranked.iterrows():rankings.append(dict(variant=variant,symbol=r.symbol,score=float(r[variant])))
    frame.to_csv(OUT/'dated_inputs.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rankings).to_csv(OUT/'rankings.csv',index=False)
    with (OUT/'selections.json').open('x',encoding='utf-8') as f:json.dump(selections,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:[r['symbol'] for r in v] for k,v in selections.items()}))

if __name__=='__main__':main()

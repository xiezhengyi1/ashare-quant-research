import json
from pathlib import Path
import pandas as pd

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'historical_quality_20261010'

def number(value):
    for suffix,scale in [('万亿',1e12),('亿',1e8),('万',1e4)]:
        if value.endswith(suffix):return float(value[:-len(suffix)])*scale
    return float(value)

def main():
    original=pd.DataFrame(json.loads((SOURCE/'original_records.json').read_text(encoding='utf-8')))
    universe=pd.DataFrame(json.loads((SOURCE/'registration.json').read_text(encoding='utf-8'))['rows'])
    reg=json.loads((OUT/'registration.json').read_text())
    records=[]
    for path in sorted((OUT/'raw').glob('*.json')):
        doc=json.loads(path.read_text(encoding='utf-8'));data=doc['payload']['data'];date=doc['cutoff']
        assert data['indicators_params']['总市值（总股本算）']['交易日期']==date.replace('-','')
        assert data['indicators_params']['总市值（总股本算）']['单位'].strip()=='元'
        lines=[[s.strip() for s in line.strip('|').split('|')] for line in data['answer'].strip().splitlines()]
        assert lines[0]==['证券代码','证券简称','总市值（总股本算）（单位：元）']
        table=[dict(zip(lines[0],row,strict=True)) for row in lines[2:]]
        assert len(table)==len(doc['symbols']) and set(r['证券代码'] for r in table)==set(doc['symbols'])
        for row in table:
            cap=number(row['总市值（总股本算）（单位：元）']);assert cap>0
            records.append(dict(cutoff=date,symbol=row['证券代码'],market_cap_cny=cap,source_file=str(path.relative_to(OUT))))
    caps=pd.DataFrame(records)
    eligible=original[~original.industry.isin(['银行','非银金融'])]
    assert set(zip(caps.cutoff,caps.symbol))==set(zip(eligible.cutoff,eligible.symbol))
    merged=eligible.merge(caps,on=['cutoff','symbol'],validate='one_to_one').merge(universe,on=['cutoff','symbol'],validate='one_to_one')
    assert (merged.publication_date<merged.cutoff).all()
    merged['implied_total_shares']=merged.market_cap_cny/merged.raw_close
    merged['cashflow_yield']=merged.cfo/merged.market_cap_cny
    merged['earnings_yield']=merged.net_profit/merged.market_cap_cny
    prior=json.loads((SOURCE/'selections.json').read_text(encoding='utf-8'))
    selections={};rankings=[]
    for cutoff in reg['windows']:
        frame=merged[merged.cutoff.eq(cutoff)&merged[['roe','cfo','net_profit']].gt(0).all(axis=1)].copy()
        frame['value_quality']=(frame.cashflow_yield.rank(pct=True)+frame.earnings_yield.rank(pct=True)+frame.roe.rank(pct=True))/3
        for variant in ['cashflow_yield','earnings_yield','value_quality']:
            ranked=frame.sort_values([variant,'symbol'],ascending=[False,True]);counts={};chosen=[]
            for _,r in ranked.iterrows():
                if counts.get(r.industry,0)==2:continue
                chosen.append(dict(symbol=r.symbol,code=r.code,name=r['name'],industry=r.industry,score=float(r[variant]),weight=.95/7))
                counts[r.industry]=counts.get(r.industry,0)+1
                if len(chosen)==7:break
            selections[cutoff+'_'+variant]=chosen
            for _,r in ranked.iterrows():rankings.append(dict(cutoff=cutoff,variant=variant,symbol=r.symbol,score=r[variant]))
        selections[cutoff+'_quality_control']=prior[cutoff+'_quality']
    merged.to_csv(OUT/'dated_inputs.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rankings).to_csv(OUT/'rankings.csv',index=False)
    with (OUT/'selections.json').open('x',encoding='utf-8') as f:json.dump(selections,f,ensure_ascii=False,indent=2)
    print('Verified dated metadata for',len(caps),'capitalizations; original disclosure dates precede cutoffs.')
    print(json.dumps({k:[r['symbol'] for r in v] for k,v in selections.items()}))

if __name__=='__main__':main()

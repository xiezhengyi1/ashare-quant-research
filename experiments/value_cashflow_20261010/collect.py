import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
from quantlab.paper.ifind import query

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'historical_quality_20261010'

def main():
    original=json.loads((SOURCE/'original_records.json').read_text(encoding='utf-8'))
    reg=json.loads((OUT/'registration.json').read_text())
    raw=OUT/'raw';raw.mkdir()
    jobs=[]
    for date in reg['windows']:
        symbols=sorted(r['symbol'] for r in original if r['cutoff']==date and r['industry'] not in ['银行','非银金融'])
        for i in range(0,len(symbols),5):jobs.append((date,i//5,symbols[i:i+5]))
    def collect(job):
        date,batch,symbols=job
        args=dict(market='A股',query=f'仅查询{"、".join(symbols)}在交易日期{date.replace("-","")}的总市值（总股本算，单位元）。只查询这一个历史指标，不查最新行情、收盘价或总股本。每个证券一行，列出证券代码和历史日期。指标参数的交易日期必须固定为{date.replace("-","")}。')
        payload=query('get_security_indicators',args)
        with (raw/f'{date}_{batch}.json').open('x',encoding='utf-8') as f:
            json.dump(dict(args=args,symbols=symbols,cutoff=date,payload=payload,captured_at=datetime.now(timezone.utc).isoformat()),f,ensure_ascii=False,indent=2)
        return date,batch
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(collect,jobs):print(result,flush=True)

if __name__=='__main__':main()

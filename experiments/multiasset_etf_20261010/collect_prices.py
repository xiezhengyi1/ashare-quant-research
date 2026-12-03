"""Archive raw and adjusted ETF quotes independently of the stock data store."""
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

OUT=Path(__file__).resolve().parent

def fetch(task):
    code,fqt,begin,end=task
    market=1 if code.startswith('SH') else 0
    url=f'https://push2his.eastmoney.com/api/qt/stock/kline/get?secid={market}.{code[2:]}&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt={fqt}&beg={begin}&end={end}'
    response=subprocess.run(['curl.exe','--fail','--silent','--show-error','--max-time','30',
        '--user-agent','Mozilla/5.0','--referer','https://quote.eastmoney.com/',url],
        check=True,capture_output=True)
    payload=json.loads(response.stdout)
    path=OUT/'raw'/f'{code}_fqt{fqt}.json'
    with path.open('x',encoding='utf-8') as stream:
        json.dump(dict(url=url,captured_at=datetime.now(timezone.utc).isoformat(),response=payload),stream,ensure_ascii=False)
    frame=pd.DataFrame([row.split(',') for row in payload['data']['klines']],columns=['date','open','close','high','low','volume_lots','amount_cny'])
    frame['date']=pd.to_datetime(frame.date)
    frame=frame.set_index('date').astype(float)
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert (frame[['open','close','high','low']]>0).all().all()
    frame.to_csv(OUT/f'{code}_fqt{fqt}.csv')
    return dict(code=code,fqt=fqt,name=payload['data']['name'],first=str(frame.index[0].date()),last=str(frame.index[-1].date()),rows=len(frame),raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def main():
    reg=json.loads((OUT/'universe.json').read_text(encoding='utf-8'))
    tasks=[(r['code'],fqt,reg['begin'],reg['end']) for r in reg['funds'] for fqt in (0,2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(fetch,tasks))
    pd.DataFrame(rows).to_csv(OUT/'download_manifest.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':
    main()

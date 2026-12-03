"""Archive Tencent raw and adjusted OHLC for the fixed forward stock basket."""
import json,subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd

OUT=Path(__file__).resolve().parent/'market_baseline'

def main():
    OUT.mkdir(exist_ok=True)
    registered=json.loads((OUT.parent/'forward_gate_protocol.json').read_text(encoding='utf-8'))
    tasks=[(r['symbol'],adjust) for r in registered['selection'] for adjust in ['', 'hfq']]
    def fetch(task):
        symbol,adjust=task
        code=symbol[-2:].lower()+symbol[:6]
        url=f'https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={code},day,2026-09-01,2026-10-09,640,{adjust}'
        body=subprocess.check_output(['curl.exe','-fLsS','--max-time','30',url])
        payload=json.loads(body)
        assert payload['code']==0
        captured=datetime.now(timezone.utc).isoformat()
        name=f'{symbol}_{adjust or "raw"}'
        (OUT/f'{name}.json').write_text(json.dumps(dict(url=url,captured_at=captured,response=payload),ensure_ascii=False),encoding='utf-8')
        values=payload['data'][code][adjust+'day']
        rows=[row[:6] for row in values]
        frame=pd.DataFrame(rows,columns=['date','open','close','high','low','volume_source_units'])
        frame=frame.astype({column:'float64' for column in frame.columns[1:]})
        assert frame.date.is_unique and frame.date.is_monotonic_increasing
        assert frame.date.min()>='2026-09-01' and frame.date.max()<='2026-10-09'
        assert ((frame.high>=frame[['open','close']].max(axis=1))&(frame.low<=frame[['open','close']].min(axis=1))).all()
        frame.to_csv(OUT/f'{name}.csv',index=False)
        return dict(symbol=symbol,adjustment=adjust or 'raw',rows=len(frame),last_date=frame.date.max(),captured_at=captured)
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(fetch,tasks))
    (OUT/'capture_summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results))

if __name__=='__main__':main()

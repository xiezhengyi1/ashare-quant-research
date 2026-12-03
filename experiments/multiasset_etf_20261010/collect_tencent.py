"""Explicit Tencent data acquisition; no automatic provider substitution."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path

OUT=Path(__file__).resolve().parent

def fetch(task):
    code,start,end,adjust=task
    symbol=code.lower()
    url=f'https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,{start},{end},640,{adjust}'
    response=subprocess.run(['curl.exe','--fail','--silent','--show-error','--max-time','30',url],check=True,capture_output=True)
    payload=json.loads(response.stdout)
    assert payload['code']==0
    path=OUT/'raw'/f'tencent_{code}_{start}_{end}_{adjust or "raw"}.json'
    with path.open('x',encoding='utf-8') as stream:
        json.dump(dict(url=url,captured_at=datetime.now(timezone.utc).isoformat(),response=payload),stream,ensure_ascii=False)
    print(path.name,flush=True)

def main():
    reg=json.loads((OUT/'universe.json').read_text(encoding='utf-8'))
    tasks=[(r['code'],start,end,adjust) for r in reg['funds']
        for start,end in [('2024-01-01','2024-12-31'),('2025-01-01','2026-10-09')]
        for adjust in ('','hfq')]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch,tasks))
    print('Completed40 archived requests.',flush=True)

if __name__=='__main__':
    main()

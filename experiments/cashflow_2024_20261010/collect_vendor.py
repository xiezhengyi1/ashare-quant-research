"""Read-only financial and dated-industry discovery; raw values are not yet PIT verified."""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime,timezone
from pathlib import Path
from quantlab.paper.ifind import query

OUT=Path(__file__).resolve().parent
reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
raw=OUT/'raw';raw.mkdir(exist_ok=True)
jobs=[]
for date in reg['cutoff_dates']:
    rows=[r for r in reg['rows'] if r['cutoff']==date]
    year=int(date[:4])-1
    for batch in range(6):
        symbols=[r['symbol'] for r in rows[batch*5:batch*5+5]]
        for kind in ['financial','industry']:
            name=f'{date}_{kind}_{batch}.json'
            if (raw/name).exists():continue
            question=(f'仅查询{"、".join(symbols)}的{year}年年度报告（固定报告期{year}1231）：实际披露日期、加权平均净资产收益率ROE(公布值)、经营活动产生的现金流量净额、归属于母公司所有者的净利润。每个股票一期一行，金额元，ROE百分比，不查其他报告期。'
                if kind=='financial' else f'查询{"、".join(symbols)}在{date}的申万一级行业名称和当日证券简称。行业截止日期固定{date}，每个股票一行。')
            jobs.append((name,dict(market='A股',query=question),symbols))
def collect(job):
    name,args,symbols=job
    payload=query('get_security_indicators',args)
    result=dict(args=args,symbols=symbols,payload=payload,captured_at=datetime.now(timezone.utc).isoformat(),
                status='vendor_discovery_not_original_vintage_verified')
    with (raw/name).open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    return name
with ThreadPoolExecutor(max_workers=1) as pool:
    for f in as_completed([pool.submit(collect,j) for j in jobs]):print(f.result(),flush=True)

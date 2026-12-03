"""One explicit capture for the frozen forward basket; never sends trading orders."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
from pathlib import Path
from urllib.request import urlopen
from experiments.news_pilot_20261010.collect_directory import post,local_date
from quantlab.paper.news_journal import observe

OUT=Path(__file__).resolve().parent/'forward_capture'
ROOT=OUT.parents[2]

def main():
    OUT.mkdir(exist_ok=True)
    started=datetime.now(timezone.utc)
    shanghai=timezone(timedelta(hours=8))
    end=started.astimezone(shanghai).date()
    start=end-timedelta(days=7)
    run=OUT/started.strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir()
    protocol=json.loads((ROOT/'experiments/fundamental_data_20261010/forward_protocol.json').read_text(encoding='utf-8'))
    def collect(security):
        code=security['symbol'][:6]
        matches=[r for r in post('/new/information/topSearch/query',{'keyWord':code,'maxNum':10}) if r['code']==code]
        assert len(matches)==1
        args=dict(stock=code+','+matches[0]['orgId'],tabName='fulltext',pageSize=30,pageNum=1,
            column='sse' if security['symbol'].endswith('.SH') else 'szse',seDate=f'{start}~{end}',isHLtitle='false')
        payload=post('/new/hisAnnouncement/query',args)
        observed=datetime.now(timezone.utc).isoformat()
        (run/f'{code}.json').write_text(json.dumps(dict(args=args,payload=payload,observed_utc=observed),ensure_ascii=False,indent=2),encoding='utf-8')
        items=payload['announcements'] or []
        complete=not payload['hasMore'] and len(items)==payload['totalAnnouncement']
        records=[]
        for item in items:
            assert item['secCode']==code
            source_date=local_date(item['announcementTime'])
            assert str(start)<=source_date<=str(end)
            record=dict(symbol=security['symbol'],source_id=item['announcementId'],source_date=source_date,
                        title=item['announcementTitle'],url='https://static.cninfo.com.cn/'+item['adjunctUrl'])
            with urlopen(record['url'],timeout=30) as response:body=response.read()
            assert body.startswith(b'%PDF')
            records.append((record,body,datetime.now(timezone.utc)))
        return dict(symbol=security['symbol'],count=len(items),reported_count=payload['totalAnnouncement'],complete=complete),records
    coverage=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for status,records in pool.map(collect,protocol['selection']):
            coverage.append(status)
            for record,body,observed in records:
                observe(OUT/'journal.sqlite',record,body,observed)
    summary=dict(started_utc=started.isoformat(),source_period=[str(start),str(end)],coverage=coverage,
        observations=sum(c['count'] for c in coverage),signals=0,orders=0,
        mode='single_completed_capture_no_background_runner',
        note='First seen is local receipt time, not historical public release time. Documents pending review.')
    (run/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()

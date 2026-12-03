"""Collect explicit earnings categories; this is not a complete all-notice directory."""
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from experiments.news_pilot_20261010.collect_directory import OUT, post, local_date

DEST = OUT/'historical_2025'

def collect(security):
    code = security['symbol'][:6]
    lookup = post('/new/information/topSearch/query', {'keyWord': code, 'maxNum': 10})
    match = [r for r in lookup if r['code'] == code]
    assert len(match) == 1
    result = []
    for category in ['category_yjyg_szsh', 'category_bndbg_szsh', 'category_yjkb_szsh']:
        args = dict(stock=code+','+match[0]['orgId'], tabName='fulltext', pageSize=30, pageNum=1,
                    column='sse' if security['symbol'].endswith('.SH') else 'szse', category=category,
                    seDate='2025-05-01~2025-09-29', isHLtitle='false')
        payload = post('/new/hisAnnouncement/query', args)
        captured = datetime.now(timezone.utc).isoformat()
        (DEST/f'{code}_{category}.json').write_text(json.dumps(dict(args=args,payload=payload,captured_at=captured),ensure_ascii=False,indent=2),encoding='utf-8')
        assert not payload['hasMore']
        rows = payload['announcements'] or []
        assert len(rows) == payload['totalAnnouncement']
        for row in rows:
            assert row['secCode'] == code
            reported = local_date(row['announcementTime'])
            assert '2025-05-01' <= reported <= '2025-09-29'
            result.append(dict(symbol=security['symbol'], announcement_id=row['announcementId'],
                title=row['announcementTitle'], source_reported_date=reported, source_category=category,
                url='https://static.cninfo.com.cn/'+row['adjunctUrl'], timestamp_precision='date_only',
                captured_at=captured, feature_admitted=False, title_screening_tags=['earnings']))
    print(code,len(result),'category entries',flush=True)
    return result

def main():
    basket=json.loads((OUT.parent/'value_cashflow_20261010/selections.json').read_text(encoding='utf-8'))['2025-05-30_cashflow_yield']
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=[row for group in pool.map(collect,basket) for row in group]
    unique={(r['symbol'],r['announcement_id']):r for r in rows}
    (DEST/'review_queue.json').write_text(json.dumps(list(unique.values()),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Unique earnings-category records',len(unique),flush=True)

if __name__=='__main__':main()

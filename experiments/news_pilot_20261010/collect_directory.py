"""Archive the full dated notice directory for the pre-existing 2026 basket."""
import json
import argparse
from datetime import datetime, timezone, date, timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from experiments.news_pilot_20261010.normalise_notices import local_date

OUT = Path(__file__).resolve().parent

def post(path, args):
    request = Request('https://www.cninfo.com.cn' + path, data=urlencode(args).encode(),
                      headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.cninfo.com.cn/'})
    with urlopen(request, timeout=30) as response:
        return json.load(response)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, choices=[2025, 2026], required=True)
    args = parser.parse_args()
    year = args.year
    destination = OUT if year == 2026 else OUT/'historical_2025'
    destination.mkdir(exist_ok=True)
    selections = json.loads((OUT.parent/'value_cashflow_20261010/selections.json').read_text(encoding='utf-8'))
    cutoff = {2025: '2025-05-30', 2026: '2026-05-29'}[year]
    basket = selections[cutoff+'_cashflow_yield']
    folder = destination/(f'directory_weekly_{year}' if year == 2025 else f'directory_segments_{year}')
    folder.mkdir(exist_ok=True)
    rows = []
    coverage = []
    def collect(security):
        code = security['symbol'][:6]
        lookup = post('/new/information/topSearch/query', {'keyWord': code, 'maxNum': 10})
        match = [item for item in lookup if item['code'] == code]
        assert len(match) == 1, (code, lookup)
        company_rows = []
        start = date(year, 5, 1)
        end = date(year, 9, 29)
        segments = []
        while start <= end:
            stop = min(start + timedelta(days=6 if year == 2025 else 13), end)
            args = dict(stock=code+','+match[0]['orgId'], tabName='fulltext', pageSize=100,
                        pageNum=1, column='sse' if security['symbol'].endswith('.SH') else 'szse',
                        seDate=f'{start}~{stop}', isHLtitle='false')
            archive = folder/f'{code}_{start}.json'
            if archive.exists():
                saved = json.loads(archive.read_text(encoding='utf-8'))
                assert saved['args'] == args
                payload, captured = saved['payload'], saved['captured_at']
            else:
                payload = post('/new/hisAnnouncement/query', args)
                captured = datetime.now(timezone.utc).isoformat()
                archive.write_text(json.dumps(dict(args=args, payload=payload,
                    captured_at=captured), ensure_ascii=False, indent=2), encoding='utf-8')
            announcements = payload['announcements'] or []
            complete = not payload['hasMore'] and len(announcements) == payload['totalAnnouncement']
            segments.append(dict(start=str(start), end=str(stop), count=len(announcements),
                                 reported_count=payload['totalAnnouncement'], complete=complete))
            for item in announcements:
                assert item['secCode'] == code
                reported_date = local_date(item['announcementTime'])
                assert str(start) <= reported_date <= str(stop)
                company_rows.append(dict(symbol=security['symbol'], announcement_id=item['announcementId'],
                    title=item['announcementTitle'], source_reported_date=reported_date,
                    timestamp_precision='date_only', url='https://static.cninfo.com.cn/'+item['adjunctUrl'],
                    captured_at=captured, feature_admitted=False))
            start = stop + timedelta(days=1)
        assert len({item['announcement_id'] for item in company_rows}) == len(company_rows)
        print(code, len(company_rows), 'notices', len(segments), 'segments', flush=True)
        return company_rows, dict(symbol=security['symbol'], segments=segments, count=len(company_rows),
                                  complete=all(s['complete'] for s in segments))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for company_rows, company_coverage in pool.map(collect, basket):
            rows.extend(company_rows)
            coverage.append(company_coverage)
    (destination/'directory_candidates.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    (destination/'directory_coverage.json').write_text(json.dumps(coverage, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Collected', len(rows), 'directory entries;',sum(not c['complete'] for c in coverage),'securities with coverage gaps; no features admitted.', flush=True)

if __name__ == '__main__':
    main()

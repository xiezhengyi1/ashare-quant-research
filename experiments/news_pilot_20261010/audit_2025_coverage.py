import json
from datetime import date, timedelta
from pathlib import Path

OUT=Path(__file__).resolve().parent/'historical_2025'
coverage=json.loads((OUT/'directory_coverage.json').read_text(encoding='utf-8'))
rows=json.loads((OUT/'directory_candidates.json').read_text(encoding='utf-8'))
assert len(coverage)==7
gaps=[]
for company in coverage:
    expected=date(2025,5,1)
    found=[r for r in rows if r['symbol']==company['symbol']]
    assert len(found)==company['count']
    assert len({r['announcement_id'] for r in found})==len(found)
    for segment in company['segments']:
        start,end=date.fromisoformat(segment['start']),date.fromisoformat(segment['end'])
        assert start==expected
        expected=end+timedelta(days=1)
        actual=[r for r in found if segment['start']<=r['source_reported_date']<=segment['end']]
        assert len(actual)==segment['count']
        if not segment['complete']:
            gaps.append(dict(symbol=company['symbol'],**segment))
    assert expected==date(2025,9,30)
result=dict(records=len(rows), securities=7, segments=sum(len(c['segments']) for c in coverage),
            complete_securities=sum(c['complete'] for c in coverage), gaps=gaps,
            missing_records=sum(g['reported_count']-g['count'] for g in gaps),
            coverage_scope='Endpoint directory for May1-Sep29; no first-version or news-universe completeness claim.')
(OUT/'coverage_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))

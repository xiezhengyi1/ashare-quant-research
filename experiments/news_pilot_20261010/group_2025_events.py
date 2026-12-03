import hashlib
import json
from collections import defaultdict
from pathlib import Path

OUT=Path(__file__).resolve().parent/'historical_2025'
sources=json.loads((OUT/'earnings_archive.json').read_text(encoding='utf-8'))
coverage=json.loads((OUT/'directory_coverage.json').read_text(encoding='utf-8'))
complete={r['symbol']:r['complete'] for r in coverage}
groups=defaultdict(list)
excluded=[]
hashes=defaultdict(list)
for row in sources:
    pdf=OUT/'earnings_originals'/f"{row['announcement_id']}.pdf"
    assert hashlib.sha256(pdf.read_bytes()).hexdigest()==row['pdf_sha256']
    hashes[row['pdf_sha256']].append(row['announcement_id'])
    title=row['title']
    if '第三季度' in title or '英文' in title:
        excluded.append(dict(source_id=row['announcement_id'],reason='Different reporting period' if '第三季度' in title else 'Translation, not new financial event'))
        continue
    assert '半年度' in title
    stage='forecast' if any(k in title for k in ['业绩预增','业绩预告','业绩预减']) else 'preliminary' if '业绩快报' in title else 'reported'
    groups[(row['symbol'],row['source_reported_date'],stage)].append(row['announcement_id'])
events=[dict(symbol=s,disclosure_date=d,period='2025-H1',stage=stage,document_ids=ids,
             issuer_directory_complete=complete[s],first_version_verified=False,feature_admitted=False)
        for (s,d,stage),ids in groups.items()]
result=dict(events=events,excluded_documents=excluded,identical_pdf_groups=[v for v in hashes.values() if len(v)>1],
            source_documents=len(sources),event_count=len(events),
            complete_directory_event_count=sum(e['issuer_directory_complete'] for e in events))
(OUT/'event_groups.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='events'},ensure_ascii=False))

"""Validate archive identity/date/integrity; do not confuse it with numeric validation."""
import hashlib,json
from datetime import datetime,timezone,timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
records=[]
for row in reg['rows']:
    base=OUT/'filings'/f"{row['cutoff']}_{row['symbol'][:6]}"
    meta=json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
    assert meta['row']==row
    selected=meta['selected']
    date=datetime.fromtimestamp(selected['announcementTime']/1000,timezone(timedelta(hours=8))).date().isoformat()
    assert date<=row['cutoff']
    assert selected['secCode']==row['symbol'][:6]
    assert hashlib.sha256(base.with_suffix('.pdf').read_bytes()).hexdigest()==meta['pdf_sha256']
    assert base.with_suffix('.txt').stat().st_size>0
    records.append(dict(cutoff=row['cutoff'],symbol=row['symbol'],publication_date=date,
        title=selected['announcementTitle'],source=meta['source_url'],pdf_sha256=meta['pdf_sha256']))
candidates=json.loads((OUT/'original_table_candidates.json').read_text(encoding='utf-8'))
complete=sum(all(r['fields'].values()) for r in candidates)
summary=dict(archived_documents=len(records),date_code_hash_checks_passed=True,
    documents_with_all_three_table_candidates=complete,
    table_candidate_status='Extraction only; current-year column, units and numeric meaning still require verification',
    pending_numeric_review=60,backtests_run=0,strategy_profitability_verified=False)
(OUT/'archive_audit.json').write_text(json.dumps(dict(summary=summary,records=records),ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary))

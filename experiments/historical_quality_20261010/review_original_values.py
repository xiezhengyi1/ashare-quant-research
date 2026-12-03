"""Reviewed current-year filing columns; vendor data is only an independent comparison."""
import json,re
from pathlib import Path
from datetime import datetime,timezone,timedelta

OUT=Path(__file__).resolve().parent
# Explicit transcriptions from archived original PDF text, including wrapped cells.
# Tuple order: ROE percent, operating cashflow CNY, parent net profit CNY.
MANUAL={
 ('2025-05-30','000063.SZ'):(11.97,11479800000,8424800000),
 ('2025-05-30','000158.SZ'):(-9.83,-867783142.92,-593467183.44),
 ('2025-05-30','000333.SZ'):(21.29,60511572000,38537237000),
 ('2025-05-30','000977.SZ'):(12.06,97960300,2291764600),
 ('2025-05-30','002031.SZ'):(-8.97,-114687874.26,-208566027.92),
 ('2025-05-30','002050.SZ'):(16.77,4366630948.36,3099165128.06),
 ('2025-05-30','002165.SZ'):(2.86,245490929.20,58495396.49),
 ('2025-05-30','002195.SZ'):(.33,-199907237.90,32461729.28),
 ('2025-05-30','002261.SZ'):(-3.96,774576602.32,-100498706.58),
 ('2025-05-30','002276.SZ'):(6.15,200602812.30,341165194.38),
 ('2025-05-30','002384.SZ'):(5.89,4986018688.48,1085641847.89),
 ('2025-05-30','002463.SZ'):(24.25,2325184965,2587236693),
 ('2025-05-30','002475.SZ'):(21.34,27116908208.53,13365651026.16),
 ('2025-05-30','601899.SH'):(25.89,48860346839,32050602437),
 ('2026-05-29','600105.SH'):(7.4799,311615210.92,233640658.03),
 ('2026-05-29','601899.SH'):(33.04,75429516296,51777327785),
 ('2026-05-29','603993.SH'):(26.61,20843060708.78,20338750797.53),
}
UNITS={('2026-05-29','000977.SZ'):10000,('2026-05-29','600089.SH'):10000,('2026-05-29','601138.SH'):1000}
candidates={(r['cutoff'],r['symbol']):r for r in json.loads((OUT/'original_table_candidates.json').read_text(encoding='utf-8'))}
vendor=json.loads((OUT/'vendor_records.json').read_text(encoding='utf-8'))
records=[];differences=[]
for v in vendor:
    key=(v['cutoff'],v['symbol']);r=candidates[key]
    meta=json.loads((OUT/'filings'/r['source_metadata']).read_text(encoding='utf-8'))
    date=datetime.fromtimestamp(meta['selected']['announcementTime']/1000,timezone(timedelta(hours=8))).date().isoformat()
    assert date<=v['cutoff']
    finance=v['industry'] in ['银行','非银金融']
    row=dict(cutoff=v['cutoff'],symbol=v['symbol'],name=v['name'],industry=v['industry'],
        source_url=r['source_url'],publication_date=date,pdf_sha256=meta['pdf_sha256'],
        extraction='not_used_financial_sector' if finance else 'reviewed_original_current_year_column')
    if not finance:
        if key in MANUAL:
            values=dict(zip(['roe','cfo','net_profit'],MANUAL[key],strict=True))
            row['review_method']='explicit_transcription_from_archived_text; complex wrapped cells retained'
        else:
            values={k:float(re.sub(r'[\s,%]','',r['fields'][k][0]['cells'][1]))*(1 if k=='roe' else UNITS.get(key,1)) for k in ['roe','cfo','net_profit']}
            row['review_method']='reviewed_first_annual_column_table_cells; explicit_unit_scale'
        row.update(values)
        row['vendor_comparison']={k:values[k]-v[k] for k in values}
        for k,diff in row['vendor_comparison'].items():
            tolerance=.0051 if k=='roe' else (55000 if key==('2025-05-30','000063.SZ') else 10000)
            if abs(diff)>tolerance:differences.append(dict(cutoff=key[0],symbol=key[1],field=k,original=values[k],vendor=v[k],difference=diff))
    records.append(row)
assert len(records)==60
nonfinancial=sum(r['extraction']!='not_used_financial_sector' for r in records)
(OUT/'original_records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'vendor_discrepancies.json').write_text(json.dumps(differences,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(dict(records=60,nonfinancial_original_records=nonfinancial,financial_exclusions=60-nonfinancial,discrepancies=differences),ensure_ascii=True,indent=2))

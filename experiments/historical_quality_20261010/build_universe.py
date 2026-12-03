"""Freeze historical liquidity universes without consulting later prices or finances."""
import hashlib
import json
from pathlib import Path
import numpy as np
from quantlab.core.io import Panel

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
codes=[c for c in panel.codes('stocks') if c.startswith(('SH60','SZ00'))]
rows=[]
for cutoff in ['2025-05-30','2026-05-29']:
    close=panel.load('close',codes=codes,end=cutoff).tail(60)
    factor=panel.load('factor',codes=codes,end=cutoff).reindex(close.index)
    volume=panel.load('volume',codes=codes,end=cutoff).reindex(close.index)
    assert str(close.index[-1].date()) == cutoff
    listed=panel.instruments('stocks').mask(close.index,codes)
    raw=close.iloc[-1]/factor.iloc[-1]
    amount=close*volume*100
    good=(listed.iloc[-1] & (amount.count()>=50) & np.isfinite(raw) & (raw>0) & (raw*100<=100000*.95/12))
    ranked=amount.median().loc[good].sort_values(ascending=False,kind='stable').head(30)
    for rank,(code,turnover) in enumerate(ranked.items(),1):
        rows.append(dict(cutoff=cutoff,rank=rank,code=code,symbol=code[2:]+'.'+code[:2],
            raw_close=float(raw[code]),median60_amount_cny=float(turnover)))
registration=dict(
    status='universe_frozen_before_financial_collection_or_returns',
    goal='Test original-filing annual quality signals in historical-asof liquid main-board universes; contributes to wider strategy search, not a success definition.',
    cutoff_dates=['2025-05-30','2026-05-29'],
    universe_rule='Top30 trailing60-session median close*volume*100 turnover, >=50 observations, listed and quoted on cutoff, raw100-share cost <=100000*.95/12. All archived mainland SH60/SZ00 names considered; no current membership filter.',
    annual_report_periods={'2025-05-30':'20241231','2026-05-29':'20251231'},
    financial_policy='Read same-year columns from original issuer annual filings published by cutoff. No use of later restated comparison columns. Unverified values cannot support a validated performance claim.',
    source_limit='Archived stock coverage and listing segments are not independently proven complete including every historical delisting. Universe reconstruction is causally sliced but source completeness remains a limitation.',
    hypotheses=['quality: two-thirds rank(ROE)+one-third rank(min(CFO/parent_profit,2)); positive inputs',
                'quality_lowvol: half quality rank plus half inverse trailing60-volatility rank; positive inputs',
                'liquidity_control: highest turnover first'],
    sizing='Top7 equally weighted .95/7; max2 per historically observed industry; no renormalization after execution failures. Existing 8/10 risk states, costs, T1 and15% target cap preserved.',
    selection='2025 diagnostic comparison selects highest net-return qualifying variant; freeze then evaluate2026. Already-explored market periods are not untouched holdout. Report all variants and costs.',
    rows=rows)
with (OUT/'registration.json').open('x',encoding='utf-8') as stream:json.dump(registration,stream,ensure_ascii=False,indent=2)
files=[Path(__file__),panel.root/'instruments/all.txt',panel.root/'calendars/day.txt']
for code in sorted(set(r['code'] for r in rows)):
    files.extend(panel.directory_of(code)/(field+'.day.bin') for field in ['close','factor','volume'])
(OUT/'universe_provenance.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2),encoding='utf-8')
print(json.dumps(rows,ensure_ascii=True,indent=2))

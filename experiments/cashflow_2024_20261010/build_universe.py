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
for cutoff in ['2024-05-31']:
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
registration=dict(status='frozen_before_financial_collection_or_returns',cutoff_dates=['2024-05-31'],annual_report_periods={'2024-05-31':'20231231'},rows=rows,universe_rule='Same historical main-board top30 trailing60 median turnover,at least50 observations,cutoff listing/quote and100share affordability;no current membership filter',financial_policy='Original issuer2023annual figures disclosed by2024-05-31;exclude finance;require positiveROE/CFO/parentprofit;no later comparative restatement',variants=['cashflow_yield','quality_control','liquidity_control'],allocation='Top7 max2 per historical industry,each0.95/7;existing costs and8/10latched risk,no resume',windows={'2024-05-31':'2024-09-30'},extension_end='2024-12-31',phases=list(range(20)),scenarios=[dict(cost=1,lag=1),dict(cost=2,lag=1),dict(cost=1,lag=2)],selection='No variant/parameter re-selection;cashflow candidate fixed by prior2025comparison;report all controls/phases and December continuation.2024not untouched historical data',market_cap_policy='Historical iFinD capitalization parameter dated exactlycutoff;A-price-equivalent capital not dual-class combinedcap;pendingoriginalshare audit',limitations='Archive historical universe completeness,trade status and fullcorporateactions provisional;no promotion or realorders')
with (OUT/'registration.json').open('x',encoding='utf-8') as f:json.dump(registration,f,ensure_ascii=False,indent=2)
files=[Path(__file__),panel.root/'instruments/all.txt',panel.root/'calendars/day.txt']
for code in sorted(set(r['code'] for r in rows)):files.extend(panel.directory_of(code)/(field+'.day.bin') for field in ['close','factor','volume'])
(OUT/'universe_provenance.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2),encoding='utf-8')
print(json.dumps(rows,ensure_ascii=False,indent=2))

"""Audit observed ETF response schemas and preserve adjustment provenance."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ADJUSTED_KEYS={
    'SH510300':'hfqday','SH510500':'hfqday','SZ159915':'hfqday',
    'SH513100':'hfqday','SH513500':'hfqday','SH518880':'hfqday','SH511010':'hfqday',
    'SH513030':'day','SH513080':'day','SH513520':'day',
}
# Read-only iFinD query on2026-10-10;unadjusted exchange quotes on2026-09-29.
IFIND_REFERENCE={
    'SH510300':(4.399,4.416), 'SH513500':(2.679,2.690),
    'SH513100':(2.291,2.324), 'SH518880':(8.500,8.519),
    'SH511010':(140.652,140.747),
}

def main():
    reg=json.loads((OUT/'universe.json').read_text(encoding='utf-8'))
    frames={};metadata=[];hashes={}
    for fund in reg['funds']:
        code=fund['code']
        for adjustment in ['raw','hfq']:
            chunks=[]
            for start,end in [('2024-01-01','2024-12-31'),('2025-01-01','2026-10-09')]:
                path=OUT/'raw'/f'tencent_{code}_{start}_{end}_{adjustment}.json'
                j=json.loads(path.read_text(encoding='utf-8'))
                table=j['response']['data'][code.lower()]
                key='day' if adjustment=='raw' else ADJUSTED_KEYS[code]
                assert [k for k in table if k in ['day','hfqday','qfqday']]==[key]
                frame=pd.DataFrame(table[key],columns=['date','open','close','high','low','volume_lots'])
                frame['date']=pd.to_datetime(frame.date)
                frame=frame.set_index('date').astype(float)
                assert len(frame)<640, 'potentially truncated response'
                assert frame.index.min()>=pd.Timestamp(start) and frame.index.max()<=pd.Timestamp(end)
                chunks.append(frame)
                hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
            frame=pd.concat(chunks)
            assert frame.index.is_unique and frame.index.is_monotonic_increasing
            assert (frame.index.dayofweek<5).all()
            assert (frame[['open','close','high','low']]>0).all().all()
            assert (frame.high>=frame[['open','close','low']].max(axis=1)).all()
            assert (frame.low<=frame[['open','close','high']].min(axis=1)).all()
            frame.to_csv(OUT/f'tencent_{code}_{adjustment}.csv')
            frames[(code,adjustment)]=frame
            metadata.append(dict(code=code,requested_adjustment=adjustment,returned_price_key=key,rows=len(frame),first=str(frame.index[0].date()),last=str(frame.index[-1].date())))
    calendar=sorted(set().union(*(f.index for (code,adj),f in frames.items() if adj=='raw')))
    missing={code:[str(d.date()) for d in calendar if d not in frames[(code,'raw')].index] for code in ADJUSTED_KEYS}
    cross=[]
    for code,values in IFIND_REFERENCE.items():
        row=frames[(code,'raw')].loc['2026-09-29']
        error=max(abs(row['open']-values[0]),abs(row['close']-values[1]))
        assert error<.00001
        cross.append(dict(code=code,date='2026-09-29',ifind_open=values[0],ifind_close=values[1],max_error=error))
    em=[]
    for code in ['SH510300','SH510500']:
        source=pd.read_csv(OUT/f'{code}_fqt0.csv',index_col=0,parse_dates=True)
        target=frames[(code,'raw')]
        common=source.index.intersection(target.index)
        error=(source.loc[common,['open','close','high','low']]-target.loc[common,['open','close','high','low']]).abs().max().max()
        assert error<.00101
        em.append(dict(code=code,common_dates=len(common),max_ohlc_error=float(error)))
    conversion=[]
    for code in ADJUSTED_KEYS:
        raw=frames[(code,'raw')];adj=frames[(code,'hfq')]
        assert raw.index.equals(adj.index)
        predicted_open=raw.open*(adj.close/raw.close)
        error=(predicted_open-adj.open).abs()
        conversion.append(dict(code=code,max_error_if_close_ratio_used_for_open=float(error.max()),days_error_exceeds_0002=int((error>.002).sum()),price_key=ADJUSTED_KEYS[code]))
    report=dict(response_count=len(hashes),calendar_dates=len(calendar),metadata=metadata,missing_observed_sessions=missing,ifind_crosscheck=cross,eastmoney_crosscheck=em,adjustment_consistency=conversion,hashes=hashes,
        status='Quotes archived and raw sample crosschecked;adjustment/distribution semantics unresolved;not ready for execution backtest',
        warnings=['hfq request returns day for3funds;do not silently assert total-return completeness','Some adjusted opens cannot be reconstructed from raw open times adjusted-close/raw-close;do not insert this ratio into stock engine','Union of observed fund sessions is not an independently verified exchange calendar','Current survivors universe;historical universe completeness not established'])
    (OUT/'price_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('responses',len(hashes),'calendar dates',len(calendar))
    print('missing',missing)
    print(pd.DataFrame(conversion).to_string(index=False))

if __name__=='__main__':
    main()

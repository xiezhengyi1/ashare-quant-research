import json
from pathlib import Path
import pandas as pd
from quantlab.core.io import Panel

OUT=Path(__file__).resolve().parent/'market_baseline'
ROOT=OUT.parents[2]
protocol=json.loads((OUT.parent/'forward_gate_protocol.json').read_text(encoding='utf-8'))
panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
rows=[]
for stock in protocol['selection']:
    symbol=stock['symbol'];code=symbol[-2:]+symbol[:6]
    raw=pd.read_csv(OUT/f'{symbol}_raw.csv',parse_dates=['date']).set_index('date')
    hfq=pd.read_csv(OUT/f'{symbol}_hfq.csv',parse_dates=['date']).set_index('date')
    assert raw.index.equals(hfq.index)
    assert raw.volume_source_units.equals(hfq.volume_source_units)
    old={k:panel.load(k,codes=[code],start='2026-09-01')[code] for k in ['close','open','factor','volume']}
    common=raw.index.intersection(old['close'].index)
    close_error=(raw.loc[common,'close']-old['close'].loc[common]/old['factor'].loc[common]).abs()
    open_error=(raw.loc[common,'open']-old['open'].loc[common]/old['factor'].loc[common]).abs()
    volume_error=(raw.loc[common,'volume_source_units']/(old['volume'].loc[common]*old['factor'].loc[common])-1).abs()
    factor=hfq.close/raw.close
    inferred_open=hfq.open/factor
    rows.append(dict(symbol=symbol,rows=len(raw),overlap_sessions=len(common),last_date=str(raw.index[-1].date()),
        raw_close_max_absolute_difference=float(close_error.max()),raw_open_max_absolute_difference=float(open_error.max()),
        volume_ratio_max_relative_difference=float(volume_error.max()),
        hfq_open_divided_by_close_factor_max_raw_error=float((inferred_open-raw.open).abs().max())))
result=dict(comparisons=rows,calendar=list(raw.index.strftime('%Y-%m-%d')),
    period='2026-09-01 through 2026-10-09, all before new trial registration',
    usable_as_forward_performance=False,
    note='Vendor adjusted OHLC need not share a multiplicative daily factor. Keep raw/adjusted panels separate until execution conversion and corporate actions are specified.')
(OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(rows))

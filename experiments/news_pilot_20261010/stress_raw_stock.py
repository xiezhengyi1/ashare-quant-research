import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.config import CostModel
from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.raw_stock_backtest import RawStockConfig,run_raw_stocks
from quantlab.paper.raw_stock_audit import audit_raw_stock

OUT=Path(__file__).resolve().parent
reg=json.loads((OUT/'raw_stock_model_registration.json').read_text(encoding='utf-8'))
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in reg['hashes'].items())
dates=pd.bdate_range('2026-01-02',periods=65)
rows=[]
for dividend in [False,True]:
    for lag in [1,2]:
        for multiplier in [1,2]:
            for exit_index in [12,35,58]:
                close=pd.DataFrame({'A':np.repeat(10.,len(dates)),'B':np.repeat(20.,len(dates))},index=dates)
                events=[]
                if dividend:
                    close.loc[dates[8]:,'A']-=.2
                    close.loc[dates[22]:,'A']-=.1
                    events=[CashDistribution('A',str(dates[7].date()),str(dates[8].date()),str(dates[15].date()),.2),
                            CashDistribution('A',str(dates[21].date()),str(dates[22].date()),str(dates[25].date()),.1)]
                targets=close*float('nan');targets.iloc[0]=[.15,.15]
                targets.iloc[4]=[.08,.15];targets.iloc[6]=[.15,.15];targets.iloc[exit_index]=0
                cost=CostModel(buy_cost=.0005*multiplier,sell_cost=.0015*multiplier,min_cost=5*multiplier,slippage_bps=5*multiplier)
                cfg=RawStockConfig(cost,lag=lag,participation=1.)
                result=run_raw_stocks(close,close,close*0+1e6,targets,close*0+.1,events,cfg)
                audit=audit_raw_stock(result,close,close,events,cost,100000.)
                assert result['positions'].iloc[-1].eq(0).all()
                rows.append(dict(dividend=dividend,lag=lag,cost_multiplier=multiplier,exit_index=exit_index,audit=audit))
(OUT/'raw_stock_stress_audit.json').write_text(json.dumps(dict(kind='synthetic_engine_validation_not_market_performance',accounts=len(rows),results=rows),indent=2),encoding='utf-8')
print('Audited',len(rows),'synthetic accounts;all closed. Max error',max(v for r in rows for v in r['audit']['maximum_errors'].values()))

"""File-based audit of decision dates, stored validation outcomes and predictions."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quantlab.paper.profit_selection import choose_candidate

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/nonlinear_profit_20261010'


def main():
    provenance=json.loads((OUT/'provenance.json').read_text(encoding='utf-8'))
    for name,expected in provenance['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
    decisions=json.loads((OUT/'updates.json').read_text())
    predictions=np.load(OUT/'predictions.npz')
    dates=pd.DatetimeIndex(predictions['dates'])
    validations=0
    for decision in decisions:
        valid_start=decision['split'].split('valid=')[1][:10]
        assert decision['last_train_label']<valid_start
        assert decision['last_valid_label']<decision['first_prediction']
        reconstructed={}
        for name,rows in decision['validation'].items():
            reconstructed[name]=[]
            for row in rows:
                key=f'fold{decision["fold"]}_{name}_cost{row["cost"]}'
                daily=pd.read_csv(OUT/f'validation/{key}_daily.csv',index_col=0,parse_dates=True)
                trades=pd.read_csv(OUT/f'validation/{key}_trades.csv')
                net=float(daily.nav.iloc[-1]/100000-1)
                dd=float((daily.nav/daily.nav.cummax()-1).min())
                paused=float(daily.risk.eq(2).mean())
                assert np.isclose(net,row['net_return']) and np.isclose(dd,row['drawdown'])
                assert np.isclose(paused,row['pause_fraction']) and len(trades)==row['trades']
                assert np.isclose(trades.fee_cny.sum(),row['fees'])
                reconstructed[name].append({'net_return':net,'drawdown':dd,'pause_fraction':paused})
                validations+=1
        assert choose_candidate(reconstructed)==decision['chosen']
        start=decision['first_prediction']
        end=decision['split'].split('test=')[1].split('..')[1]
        selected=(dates>=start)&(dates<=end)
        if decision['chosen']=='cash':
            assert np.isnan(predictions['profit_selector'][selected]).all()
        else:
            np.testing.assert_allclose(predictions['profit_selector'][selected],predictions[decision['chosen']][selected],equal_nan=True)
    results=json.loads((OUT/'results.json').read_text())
    assert len(results)==12
    for row in results:
        daily=pd.read_csv(OUT/'runs'/row['run']/'daily.csv',index_col=0,parse_dates=True)
        assert np.isclose(daily.nav.iloc[-1]/100000-1,row['net_return'])
        annual=daily.returns.groupby(daily.index.year).apply(lambda s:(1+s).prod()-1)
        for year,value in annual.items():assert np.isclose(value,row['annual'][str(year)])
    result={'hashes_verified':len(provenance['sha256']),'decisions_reconstructed':len(decisions),
        'validation_accounts_reconstructed':validations,'evaluation_accounts':len(results),
        'selector_prediction_arrays_verified':True,'first_date':str(dates[0].date()),'last_date':str(dates[-1].date())}
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()

"""Reproducible historical rolling model update experiment, paper only."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.research_restart.ml_features import factor_frames,ranked_design,forward_open_return
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.io import Panel
from quantlab.core.cv import make_folds,assert_no_leakage
from quantlab.core.backtest import BacktestConfig,run_backtest
from quantlab.paper.adaptive_model import fit_candidate,predict
from quantlab.paper.recent_replay import verify

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/adaptive_learning_20261010'


def save(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
    (OUT/'models').mkdir(); (OUT/'runs').mkdir()
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    cal=panel.calendar[(panel.calendar>=reg['data_start'])&(panel.calendar<reg['test_end_exclusive'])]
    pool=panel.instruments('univ_liquid300')
    codes=[c for c in pool.codes() if c.startswith(('SH60','SZ00'))]
    mask=pool.mask(cal,codes); codes=list(mask.columns[mask.any(axis=0)]); mask=mask[codes]
    print(f'Loading {len(codes)} stocks and {len(cal)} dates',flush=True)
    f={field:panel.load(field,codes=codes,start=cal[0],end=cal[-1]) for field in ('close','open','high','low','factor','volume')}
    raw=f['close']/f['factor'];amount=f['close']*f['volume']*100
    market=panel.load('close',codes=['SH000300'],start=cal[0],end=cal[-1])['SH000300']
    names,x,t,j=ranked_design(factor_frames(f['close'],f['open'],f['high'],f['low'],raw,amount),mask)
    label=forward_open_return(f['open'],mask)
    y=(label.rank(axis=1,pct=True)-.5).to_numpy()[t,j]
    folds={span:make_folds(cal,test_start=reg['test_start'],test_end=reg['test_end_exclusive'],
        train_span=span,valid_span=63,test_span=20,step=20,embargo_days=5,label_horizon=21,mode='rolling',min_train=126)
        for span in reg['windows']}
    count=len(folds[252]);assert count==len(folds[504])
    pred={name:np.full(mask.shape,np.nan) for name in ('static252','rolling252','adaptive')}
    records=[]
    for k in range(count):
        fitted={};losses={};fold_records=[]
        for span in reg['windows']:
            fold=folds[span][k];assert_no_leakage(fold,21,5)
            coefficients,loss,test,ntrain,nvalid=fit_candidate(x,y,t,fold)
            fitted[span]=coefficients;losses[span]=loss
            record={'fold':k,'window':span,'train':[fold.train.start,fold.train.stop],
                'valid':[fold.valid.start,fold.valid.stop],'test':[fold.test.start,fold.test.stop],
                'split':fold.describe(cal),'train_samples':ntrain,'valid_samples':nvalid,'validation_mse':loss,
                'last_train_label':str(cal[fold.train.stop-1+21].date()),
                'last_valid_label':str(cal[fold.valid.stop-1+21].date()),
                'first_prediction':str(cal[fold.test.start].date()),'features':names,'coefficients':coefficients.tolist()}
            save(f'models/fold{k}_window{span}.json',record);fold_records.append(record)
        assert folds[252][k].test==folds[504][k].test
        chosen=min(reg['windows'],key=lambda span:(losses[span],span))
        if k==0:static=fitted[252].copy()
        for name,coef in [('static252',static),('rolling252',fitted[252]),('adaptive',fitted[chosen])]:
            pred[name][t[test],j[test]]=predict(x[test],coef)
        records.append({'fold':k,'chosen_window':chosen,'validation_mse':losses,
            'start':str(cal[fold.test.start].date()),'end':str(cal[fold.test.stop-1].date()),
            'prediction_samples':int(test.sum()),'last_known_validation_label':fold_records[-1]['last_valid_label']})
        print(f'Fold {k+1}/{count}: window={chosen}, valid MSE={losses[chosen]:.6f}, predictions={test.sum()}',flush=True)
    positions=np.concatenate([np.arange(fold.test.start,fold.test.stop) for fold in folds[252]])
    dates=cal[positions];assert np.all(np.diff(positions)==1)
    scores={name:pd.DataFrame(p,index=cal,columns=codes).loc[dates] for name,p in pred.items()}
    scores['adaptive_vol10']=scores['adaptive']
    scores['momentum20_control']=(f['close']/f['close'].shift(20)-1).where(mask).loc[dates]
    np.savez_compressed(OUT/'predictions.npz',dates=dates.strftime('%Y-%m-%d').to_numpy(dtype=str),
        codes=np.array(codes,dtype=str),**{name:score.to_numpy() for name,score in scores.items()})
    save('updates.json',records)
    source_paths=[Path(__file__),OUT/'registration.json',ROOT/'quantlab/paper/adaptive_model.py',
        ROOT/'experiments/research_restart/ml_features.py',ROOT/'quantlab/core/backtest.py',ROOT/'quantlab/core/cv.py',
        panel.root/'calendars/day.txt',panel.root/'instruments/univ_liquid300.txt',panel.root/'features/sh000300/close.day.bin']
    source_paths += [panel.root/'features'/c.lower()/f'{field}.day.bin' for c in codes for field in f]
    save('provenance.json',{'sha256':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
        'data_end':str(cal[-1].date()),'prediction_end':str(dates[-1].date()),'stock_count':len(codes),'fold_count':count})
    vol_budget=(.10/(market.pct_change(fill_method=None).rolling(60,min_periods=60).std()*np.sqrt(243))).clip(upper=.95)
    rows=[];audits={}
    for name in reg['heads']:
        for scenario in reg['scenarios']:
            cost,lag=scenario['cost'],scenario['lag']
            def weights(i,s,e,held,nav):
                day=dates[i+1-lag]
                budget=float(vol_budget.loc[day]) if name=='adaptive_vol10' else .95
                affordable=raw.loc[day].to_numpy()*100 <= nav*budget/12
                selected=np.flatnonzero(e&np.isfinite(s)&affordable)
                selected=selected[np.argsort(-s[selected],kind='stable')][:12]
                if not len(selected):return {0:0.0}
                return {int(n):min(.15,budget/len(selected)) for n in selected}
            cfg=BacktestConfig(spec=PortfolioSpec(top_k=12,max_weight=.15,signal_lag=lag,deal_price='open',risk_degree=.95,
                rebalance_mode='target_weights',participation_limit=.001),
                cost=CostModel(buy_cost=.0005*cost,sell_cost=.0015*cost,min_cost=5*cost,slippage_bps=5*cost),
                initial_cash=100000,rebalance_every=20,enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
            result=run_backtest(scores[name],close_adj=f['close'],open_adj=f['open'],factor=f['factor'],
                amount=amount,eligible=mask,config=cfg,weight_fn=weights)
            key=f'{name}_cost{cost}_lag{lag}'
            audits[key]=verify(result,f['close'].ffill(),cost)
            folder=OUT/'runs'/key;folder.mkdir()
            result.trades.to_csv(folder/'trades.csv',index=False)
            pd.DataFrame({'nav':result.nav,'cash':result.cash,'returns':result.returns,'risk':result.drawdown_state,
                'exposure':result.weights.sum(axis=1)}).to_csv(folder/'daily.csv')
            annual=result.returns.groupby(result.returns.index.year).apply(lambda s:float((1+s).prod()-1)).to_dict()
            row={'run':key,'head':name,'cost':cost,'lag':lag,'return':float(result.nav.iloc[-1]/100000-1),
                'drawdown':float((result.nav/result.nav.cummax()-1).min()),'trades':len(result.trades),
                'paused_fraction':float(result.drawdown_state.eq(2).mean()),'mean_exposure':float(result.weights.sum(axis=1).mean()),
                'annual':annual,'fees':float(result.trades.fee_cny.sum())}
            rows.append(row)
            with (OUT/'trials.jsonl').open('a',encoding='utf-8') as journal:journal.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
    save('results.json',rows);save('verification.json',audits)
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
    static_base=next(r for r in rows if r['head']=='static252' and r['cost']==r['lag']==1)
    control=next(r for r in rows if r['head']=='momentum20_control' and r['cost']==r['lag']==1)
    checks={}
    for name in ('adaptive','adaptive_vol10'):
        group=[r for r in rows if r['head']==name];base=group[0]
        checks[name]={'all_cost_scenarios_positive':all(r['return']>0 for r in group),
            'drawdown':abs(base['drawdown'])<=.15,'positive_both_years':all(v>0 for v in base['annual'].values()),
            'pause_fraction':base['paused_fraction']<=.1,'exposure':base['mean_exposure']>=.1,
            'beats_static':base['return']>static_base['return'],'beats_momentum':base['return']>control['return'],
            'future_paper_evidence':False}
    save('promotion.json',{'checks':checks,'promoted':[],'goal_complete':False})


if __name__=='__main__':main()

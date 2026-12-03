"""Fixed nonlinear candidates selected by matured validation net profit."""
import hashlib
import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments.research_restart.ml_features import factor_frames,ranked_design,forward_open_return
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.io import Panel
from quantlab.core.cv import make_folds,assert_no_leakage
from quantlab.core.backtest import BacktestConfig,run_backtest
from quantlab.paper.adaptive_model import fit_ridge,predict
from quantlab.paper.profit_selection import choose_candidate
from quantlab.paper.recent_replay import verify

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/nonlinear_profit_20261010'


def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
    (OUT/'models').mkdir();(OUT/'runs').mkdir();(OUT/'validation').mkdir()
    panel=Panel(ROOT/'data/qlib/cn_data_v2',volume_scale=100.)
    cal=panel.calendar[(panel.calendar>=reg['data_start'])&(panel.calendar<reg['test_end_exclusive'])]
    pool=panel.instruments('univ_liquid300')
    codes=[c for c in pool.codes() if c.startswith(('SH60','SZ00'))]
    mask=pool.mask(cal,codes);codes=list(mask.columns[mask.any(axis=0)]);mask=mask[codes]
    f={field:panel.load(field,codes=codes,start=cal[0],end=cal[-1]) for field in ('close','open','high','low','factor','volume')}
    raw=f['close']/f['factor'];amount=f['close']*f['volume']*100
    names,x,t,j=ranked_design(factor_frames(f['close'],f['open'],f['high'],f['low'],raw,amount),mask)
    label=forward_open_return(f['open'],mask)
    y=(label.rank(axis=1,pct=True)-.5).to_numpy()[t,j]
    complete=np.isfinite(x).all(axis=1)
    folds=make_folds(cal,test_start=reg['test_start'],test_end=reg['test_end_exclusive'],train_span=504,
        valid_span=63,test_span=20,step=20,embargo_days=5,label_horizon=21,mode='rolling',min_train=126)
    pred={name:np.full(mask.shape,np.nan) for name in reg['heads']}
    decisions=[];audits={};rows=[]
    paths=[Path(__file__),OUT/'registration.json',ROOT/'quantlab/paper/profit_selection.py',ROOT/'quantlab/paper/adaptive_model.py',
        ROOT/'quantlab/core/backtest.py',ROOT/'quantlab/core/cv.py',ROOT/'experiments/research_restart/ml_features.py',
        panel.root/'calendars/day.txt',panel.root/'instruments/univ_liquid300.txt']
    paths += [panel.root/'features'/c.lower()/f'{field}.day.bin' for c in codes for field in f]
    save('provenance.json',{'sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'lightgbm_version':lgb.__version__,'stocks':len(codes),'folds':len(folds),'features':names})

    def replay(score,cost=1,lag=1):
        dates=score.index
        def weights(i,s,e,held,nav):
            day=dates[i+1-lag]
            affordable=raw.loc[day].to_numpy()*100<=nav*.95/12
            selected=np.flatnonzero(e&np.isfinite(s)&affordable)
            selected=selected[np.argsort(-s[selected],kind='stable')][:12]
            if not len(selected):return {0:0.0}
            return {int(n):min(.15,.95/len(selected)) for n in selected}
        cfg=BacktestConfig(spec=PortfolioSpec(top_k=12,max_weight=.15,signal_lag=lag,deal_price='open',risk_degree=.95,
            rebalance_mode='target_weights',participation_limit=.001),
            cost=CostModel(buy_cost=.0005*cost,sell_cost=.0015*cost,min_cost=5*cost,slippage_bps=5*cost),
            initial_cash=100000,rebalance_every=20,enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
        return run_backtest(score,close_adj=f['close'],open_adj=f['open'],factor=f['factor'],amount=amount,
            eligible=mask,config=cfg,weight_fn=weights)

    def summarize(result):
        return {'net_return':float(result.nav.iloc[-1]/100000-1),'drawdown':float((result.nav/result.nav.cummax()-1).min()),
            'pause_fraction':float(result.drawdown_state.eq(2).mean()),'mean_exposure':float(result.weights.sum(axis=1).mean()),
            'trades':len(result.trades),'fees':float(result.trades.fee_cny.sum())}

    for fold in folds:
        assert_no_leakage(fold,21,5)
        tr=complete & np.isfinite(y) & (t>=fold.train.start)&(t<fold.train.stop)
        va=complete & (t>=fold.valid.start)&(t<fold.valid.stop)
        te=complete & (t>=fold.test.start)&(t<fold.test.stop)
        validation={};models={}
        for name,params in reg['models'].items():
            if name=='ridge504':
                model=fit_ridge(x[tr],y[tr]);p=predict(x[va],model)
                save(f'models/fold{fold.index}_{name}.json',{'features':names,'coefficients':model.tolist()})
            else:
                settings=dict(reg['lightgbm']);rounds=settings.pop('num_boost_round')
                model=lgb.train({**settings,**params},lgb.Dataset(x[tr],label=y[tr],feature_name=names),num_boost_round=rounds)
                (OUT/f'models/fold{fold.index}_{name}.txt').write_text(model.model_to_string(),encoding='utf-8')
                p=model.predict(x[va],num_threads=4)
            models[name]=model
            values=np.full((fold.valid.stop-fold.valid.start,len(codes)),np.nan)
            values[t[va]-fold.valid.start,j[va]]=p
            score=pd.DataFrame(values,index=cal[fold.valid],columns=codes)
            validation[name]=[]
            for cost in (1,2):
                result=replay(score,cost)
                key=f'fold{fold.index}_{name}_cost{cost}'
                audits[key]=verify(result,f['close'].ffill(),cost)
                validation[name].append({'cost':cost,**summarize(result)})
                result.trades.to_csv(OUT/f'validation/{key}_trades.csv',index=False)
                pd.DataFrame({'nav':result.nav,'cash':result.cash,'risk':result.drawdown_state}).to_csv(OUT/f'validation/{key}_daily.csv')
        chosen=choose_candidate(validation)
        decision={'fold':fold.index,'split':fold.describe(cal),'train':[fold.train.start,fold.train.stop],
            'valid':[fold.valid.start,fold.valid.stop],'test':[fold.test.start,fold.test.stop],
            'last_train_label':str(cal[fold.train.stop-1+21].date()),'last_valid_label':str(cal[fold.valid.stop-1+21].date()),
            'first_prediction':str(cal[fold.test.start].date()),'chosen':chosen,'validation':validation,'train_samples':int(tr.sum())}
        save(f'models/fold{fold.index}_decision.json',decision);decisions.append(decision)
        for name,model in models.items():
            p=predict(x[te],model) if name=='ridge504' else model.predict(x[te],num_threads=4)
            pred[name][t[te],j[te]]=p
            if chosen==name:pred['profit_selector'][t[te],j[te]]=p
        print(f'Fold {fold.index+1}/{len(folds)} chosen={chosen}',flush=True)
    positions=np.concatenate([np.arange(fold.test.start,fold.test.stop) for fold in folds])
    dates=cal[positions];assert np.all(np.diff(positions)==1)
    save('updates.json',decisions)
    scores={name:pd.DataFrame(values,index=cal,columns=codes).loc[dates] for name,values in pred.items()}
    np.savez_compressed(OUT/'predictions.npz',dates=dates.strftime('%Y-%m-%d').to_numpy(dtype=str),
        codes=np.array(codes,dtype=str),**{name:score.to_numpy() for name,score in scores.items()})
    for name,score in scores.items():
        for scenario in reg['scenarios']:
            cost,lag=scenario['cost'],scenario['lag']
            result=replay(score,cost,lag);key=f'{name}_cost{cost}_lag{lag}'
            audits[key]=verify(result,f['close'].ffill(),cost)
            folder=OUT/'runs'/key;folder.mkdir()
            result.trades.to_csv(folder/'trades.csv',index=False)
            pd.DataFrame({'nav':result.nav,'cash':result.cash,'returns':result.returns,'risk':result.drawdown_state,
                'exposure':result.weights.sum(axis=1)}).to_csv(folder/'daily.csv')
            annual=result.returns.groupby(result.returns.index.year).apply(lambda s:float((1+s).prod()-1)).to_dict()
            row={'run':key,'head':name,'cost':cost,'lag':lag,**summarize(result),'annual':annual}
            rows.append(row)
            with (OUT/'trials.jsonl').open('a',encoding='utf-8') as journal:journal.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
    save('results.json',rows);save('verification.json',audits)
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
    checks={}
    for name in reg['heads']:
        group=[r for r in rows if r['head']==name];base=group[0]
        checks[name]={'positive_all_costs':all(r['net_return']>0 for r in group),'drawdown':abs(base['drawdown'])<=.15,
            'positive_both_years':all(v>0 for v in base['annual'].values()),'pause':base['pause_fraction']<=.1,
            'exposure':base['mean_exposure']>=.1,'independent_forward_evidence':False}
    save('promotion.json',{'checks':checks,'promoted':[],'goal_complete':False})


if __name__=='__main__':main()

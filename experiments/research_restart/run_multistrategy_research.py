"""Pre-registered shared multi-task learning and single-account strategy mix."""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.research_restart.ml_features import factor_frames,ranked_design,forward_open_return
from experiments.research_restart.multitask_portfolio import SharedMLP,auxiliary_targets,StrategyAllocation
from experiments.research_restart.ranking_training import date_groups,DateRankIC
from experiments.research_restart.strategy_signals import make_signals
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.backtest import BacktestConfig,run_backtest
from quantlab.core.cv import make_folds,assert_no_leakage
from quantlab.core.io import Panel
from quantlab.core.metrics import cross_sectional_ic,max_drawdown

OUT=ROOT/"experiments/research_restart/multistrategy_research_01"
SEEDS=[42,7,2026]
VARIANTS=["return_only","joint_tasks"]


def fit_model(X,Y,tr,va,variant,seed,metric):
    torch.manual_seed(seed)
    model=SharedMLP(X.shape[1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    train_x,train_y=torch.from_numpy(X[tr]),torch.from_numpy(Y[tr])
    valid_x=torch.from_numpy(X[va])
    weights=torch.tensor([1.,0.,0.] if variant=="return_only" else [1.,.25,.25])
    best_score=-float("inf")
    best_epoch=0
    history=[]
    for epoch in range(1,31):
        model.train()
        order=torch.randperm(len(train_x))
        losses=[]
        for ids in order.split(8192):
            optimizer.zero_grad()
            loss=(((model(train_x[ids])-train_y[ids])**2).mean(dim=0)*weights).sum()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation=model(valid_x).numpy()
        score=metric(validation[:,0],None)[1]
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),valid_rank_ic=score))
        if score>best_score:
            best_score=score
            best_epoch=epoch
            best_state=copy.deepcopy(model.state_dict())
        if epoch-best_epoch>=5:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model,best_epoch,history


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir()
    original=ROOT/"experiments/research_restart/ml_research_01"
    previous=json.loads((original/"registration.json").read_text(encoding="utf-8"))
    configs=[]
    for model in VARIANTS:
        configs.append((f"{model}__single",[(model,1.,12)]))
        configs.append((f"{model}__three_strategies",[(model,1/3,4),("momentum",1/3,4),("low_volatility",1/3,4)]))
        configs.append((f"{model}__four_strategies",[(model,.25,3),("momentum",.25,3),("low_volatility",.25,3),("reversal20",.25,3)]))
    configs += [(f"{rule}__single",[(rule,1.,12)]) for rule in ["momentum","low_volatility","reversal20"]]
    configs += [("previous_lgb_half_momentum",[("previous_lgb_half_momentum",1.,12)])]
    registration=dict(date="2026-10-03",purpose="annual stability through fixed strategy mixtures and auxiliary training",
        configs=configs,cv=previous["cv"],constraints=previous["constraints"],seeds=SEEDS,
        trained_models=30,candidate_configurations=6,reference_configurations=4,account_replays=20,
        prior_candidates_at_least=86,total_candidates_at_least=92,
        architecture="17->32 ReLU/dropout.1 ->16 ReLU ->3 heads; identical architecture for both variants",
        losses=dict(return_only=[1,0,0],joint_tasks=[1,.25,.25]),
        auxiliary_targets="future close-return std over t+2..t+21; log future mean turnover / trailing20 mean turnover",
        all_targets="daily eligible cross-sectional percentile minus .5; all training variants require all 3 observed targets",
        optimizer=dict(name="AdamW",learning_rate=.001,weight_decay=.001,batch=8192,max_epochs=30,patience=5),
        selection="past validation mean return RankIC only; equal mean predictions of all3 seeds, never choose seed by test",
        inference="complete causal features, no future-label filter; auxiliary outputs of return-only network not evaluated",
        combination="combine target stock weights in a SINGLE account, no averaging independent account NAVs",
        rebalancing="every20 sessions for all rules; reversal is trailing20, not high-frequency or original reversal5",
        overlap="sum strategy weights per stock and cap at15%; clipped/missing allocation remains cash, never redistribute",
        execution="next open,100 shares; 95% normal target; previous raw close affordability by allocated per-name budget",
        risk="keep previous8%/10% latched rule; changing recovery or risk ceiling requires separate user direction",
        costs="base and double buy/sell rates, minimum commission and modeled slippage; includes slip in fee_cny",
        limitations=previous["limitations"],valuation="unchanged250-session quote-gap writeoff; not legal delisting evidence",
        versions=dict(torch=torch.__version__),device="CPU",no_post_result_weight_search=True,
        source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in [
            "experiments/research_restart/run_multistrategy_research.py","experiments/research_restart/multitask_portfolio.py",
            "experiments/research_restart/ml_features.py","quantlab/core/backtest.py","quantlab/core/cv.py"]})
    (OUT/"registration.json").write_text(json.dumps(registration,ensure_ascii=False,indent=2),encoding="utf-8")
    journal=(OUT/"trials.jsonl").open("w",encoding="utf-8")
    for name,legs in configs:
        journal.write(json.dumps(dict(event="registered",config_id=name,legs=legs))+"\n")
    journal.flush()
    panel=Panel(ROOT/"data/qlib/cn_data_v2",volume_scale=100.)
    cal=panel.calendar[(panel.calendar>="2010-01-01")&(panel.calendar<="2023-12-31")]
    pool=panel.instruments("univ_liquid300")
    mask=pool.mask(cal,pool.codes())
    codes=list(mask.columns[mask.any(axis=0)])
    mask=mask[codes]
    print(f"Registered30 models and20 account replays; loading{len(codes)} stocks",flush=True)
    frames={f:panel.load(f,codes=codes,start=cal[0],end=cal[-1]) for f in ["close","open","high","low","factor","volume"]}
    raw=frames["close"]/frames["factor"]
    amount=frames["close"]*frames["volume"]*100.
    names,X,t,j=ranked_design(factor_frames(frames["close"],frames["open"],frames["high"],frames["low"],raw,amount),mask)
    target_return=forward_open_return(frames["open"],mask)
    vol,shock=auxiliary_targets(frames["close"],amount)
    targets=[target_return,vol.where(mask&np.isfinite(vol)),shock.where(mask&np.isfinite(shock))]
    Y=np.column_stack([(y.rank(axis=1,pct=True)-.5).to_numpy()[t,j] for y in targets]).astype(np.float32)
    complete=np.isfinite(X).all(axis=1)
    labeled=complete&np.isfinite(Y).all(axis=1)
    dates=cal[cal>="2019-01-01"]
    folds=make_folds(cal,test_start="2019-01-01",test_end="2023-12-31",**registration["cv"])
    assert cal[np.concatenate([np.arange(f.test.start,f.test.stop) for f in folds])].equals(dates)
    predictions={(v,k):np.full(mask.shape,np.nan,dtype=np.float32) for v in VARIANTS for k in range(3)}
    fits=[]
    (OUT/"models").mkdir()
    for f in folds:
        assert_no_leakage(f,21,5)
        tr=labeled&(t>=f.train.start)&(t<f.train.stop)
        va=labeled&(t>=f.valid.start)&(t<f.valid.stop)
        te=complete&(t>=f.test.start)&(t<f.test.stop)
        assert t[tr].max()+21<f.valid.start and t[va].max()+21<f.test.start
        metric=DateRankIC(Y[va,0],date_groups(t[va]))
        test_x=torch.from_numpy(X[te])
        print(f.describe(cal),flush=True)
        for variant in VARIANTS:
            average=np.zeros((int(te.sum()),3),dtype=np.float32)
            for seed in SEEDS:
                model,epoch,history=fit_model(X,Y,tr,va,variant,seed,metric)
                with torch.no_grad():
                    pred=model(test_x).numpy()
                average+=pred/len(SEEDS)
                path=OUT/"models"/f"fold{f.index}_{variant}_seed{seed}.pt"
                torch.save(dict(feature_names=names,state_dict=model.state_dict(),epoch=epoch,seed=seed,variant=variant),path)
                restored=SharedMLP(len(names))
                restored.load_state_dict(torch.load(path,weights_only=True)["state_dict"])
                restored.eval()
                sample=np.linspace(0,len(test_x)-1,100,dtype=int)
                with torch.no_grad():
                    error=float(np.max(np.abs(restored(test_x[sample]).numpy()-pred[sample])))
                assert error<1e-6
                fits.append(dict(fold=f.index,variant=variant,seed=seed,split=f.describe(cal),train_samples=int(tr.sum()),
                    valid_samples=int(va.sum()),test_samples=int(te.sum()),best_epoch=epoch,epochs_run=len(history),history=history,
                    last_train_label_date=str(cal[t[tr].max()+21].date()),last_valid_label_date=str(cal[t[va].max()+21].date()),
                    restored_predictions=100,maximum_restore_error=error))
                print(f"  {variant} seed{seed}: epoch={epoch}, validIC={history[epoch-1]['valid_rank_ic']:.4f}",flush=True)
            for k in range(3):
                predictions[variant,k][t[te],j[te]]=average[:,k]
    (OUT/"fits.json").write_text(json.dumps(dict(features=names,fits=fits),indent=2),encoding="utf-8")
    rules=make_signals(frames["close"],mask)
    scores={"momentum":rules["risk_scaled_momentum"].loc[dates].where(mask.loc[dates]),
            "low_volatility":rules["low_volatility60"].loc[dates].where(mask.loc[dates]),
            "reversal20":-rules["momentum20"].loc[dates].where(mask.loc[dates])}
    old_prediction=pd.read_parquet(original/"predictions_lgb_rank.parquet")
    assert old_prediction.index.equals(dates) and old_prediction.columns.tolist()==codes
    scores["previous_lgb_half_momentum"]=(.5*old_prediction.rank(axis=1,pct=True)+.5*scores["momentum"].rank(axis=1,pct=True))
    diagnostics=[]
    for variant in VARIANTS:
        for k,name in enumerate(["return","volatility","volume_shock"]):
            pred=pd.DataFrame(predictions[variant,k],index=cal,columns=codes).loc[dates]
            pred.to_parquet(OUT/f"predictions_{variant}_{name}.parquet")
            assert pred.notna().equals(old_prediction.notna())
            if variant=="return_only" and k>0:
                continue
            ic=cross_sectional_ic(pred,targets[k].loc[dates],method="spearman")
            ic.to_csv(OUT/f"rank_ic_{variant}_{name}.csv")
            diagnostics.append(dict(variant=variant,task=name,mean_rank_ic=float(ic.mean()),
                year_rank_ic={str(y):float(s.mean()) for y,s in ic.groupby(ic.index.year)}))
        scores[variant]=pd.DataFrame(predictions[variant,0],index=cal,columns=codes).loc[dates]
    (OUT/"prediction_diagnostics.json").write_text(json.dumps(diagnostics,indent=2),encoding="utf-8")
    score_arrays={name:s.to_numpy() for name,s in scores.items()}
    rows=[]; annual=[]; accounts={}
    signal=pd.DataFrame(0.,index=dates,columns=codes)
    for name,legs in configs:
        for multiple in [1,2]:
            allocation=StrategyAllocation(legs,score_arrays,raw.loc[dates].to_numpy())
            cfg=BacktestConfig(spec=PortfolioSpec(top_k=12,n_drop=1,max_weight=.15,signal_lag=1,deal_price="open",
                risk_degree=.95,rebalance_mode="target_weights",participation_limit=.1),
                cost=CostModel(buy_cost=.0005*multiple,sell_cost=.0015*multiple,min_cost=5.*multiple,slippage_bps=5.*multiple),
                initial_cash=100000.,rebalance_every=20,enforce_weight_limit=True,drawdown_limits=(.08,.10))
            result=run_backtest(signal,close_adj=frames["close"],open_adj=frames["open"],factor=frames["factor"],
                amount=amount,eligible=mask,config=cfg,weight_fn=allocation)
            error=float(result.cash.iloc[-1]-100000.-result.trades.cash_change_cny.sum()-result.meta["writeoff_recovery_cny"])
            assert result.meta["cash_shortfall_days"]==0 and abs(error)<.01
            assert not (result.trades.date.map(result.drawdown_state).eq(2)&result.trades.adjusted_shares.gt(0)).any()
            pause=result.drawdown_state.index[result.drawdown_state.eq(2)]
            yearly={str(y):float(np.prod(1+s)-1) for y,s in result.returns.groupby(result.returns.index.year)}
            rolling=result.nav/result.nav.shift(243)-1
            row=dict(config_id=name,cost_multiple=multiple,total_return=float(result.nav.iloc[-1]/100000.-1),
                final_nav_cny=float(result.nav.iloc[-1]),max_drawdown=float(max_drawdown(result.nav)),annual_returns=yearly,
                positive_years=sum(v>0 for v in yearly.values()),worst_year=min(yearly.values()),
                worst_rolling_243_return=float(rolling.min()),mean_exposure=float(result.weights.sum(axis=1).mean()),
                invested_days=int(result.n_holdings.gt(0).sum()),first_pause_date=str(pause[0].date()) if len(pause) else None,
                transaction_cost_including_slippage_cny=float(result.trades.fee_cny.sum()),orders=len(result.trades),
                writeoff_loss_cny=float(result.writeoff_loss.sum()),cash_reconciliation_error=error,accepted=False)
            for year in yearly:
                d=result.nav.index[result.nav.index.year==int(year)]
                annual.append(dict(config_id=name,cost_multiple=multiple,year=int(year),return_net=yearly[year],
                    invested_days=int(result.n_holdings.loc[d].gt(0).sum()),mean_exposure=float(result.weights.loc[d].sum(axis=1).mean()),
                    final_nav_cny=float(result.nav.loc[d].iloc[-1])))
            directory=OUT/name/f"cost{multiple}"
            directory.mkdir(parents=True)
            result.trades.to_csv(directory/"trades.csv",index=False)
            pd.DataFrame(dict(nav=result.nav,cash=result.cash,returns=result.returns,exposure=result.weights.sum(axis=1),
                holdings=result.n_holdings,drawdown_state=result.drawdown_state,writeoff_loss=result.writeoff_loss)).to_csv(directory/"daily.csv")
            (directory/"execution.json").write_text(json.dumps(result.meta,indent=2),encoding="utf-8")
            (directory/"strategy_targets.json").write_text(json.dumps(allocation.decisions),encoding="utf-8")
            rows.append(row)
            accounts[name,multiple]=result.returns
            journal.write(json.dumps(dict(event="completed",**row))+"\n");journal.flush()
            print(f"{name} cost{multiple}: net={row['total_return']:.2%}, years+={row['positive_years']}, DD={row['max_drawdown']:.2%}, pause={row['first_pause_date']}",flush=True)
    reference=next(r for r in rows if r["config_id"]=="previous_lgb_half_momentum" and r["cost_multiple"]==1)
    old_result=next(r for r in json.loads((original/"results.json").read_text()) if r["config_id"]=="lgb_rank__half_momentum__every20")
    assert abs(reference["total_return"]-old_result["total_return"])<1e-8
    journal.close()
    (OUT/"results.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(annual).to_csv(OUT/"continuous_annual_breakdown.csv",index=False)
    for multiple in [1,2]:
        pd.DataFrame({name:series for (name,cost),series in accounts.items() if cost==multiple}).corr().to_csv(OUT/f"account_return_correlation_cost{multiple}.csv")
    print("Completed30 training runs,3000 restored samples,20 continuous accounts; all unaccepted",flush=True)


if __name__=="__main__":
    main()

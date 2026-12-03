"""Loss ablation with common causal data, validation metric and execution."""
import hashlib
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.research_restart.ml_features import factor_frames, ranked_design, forward_open_return
from experiments.research_restart.ranking_training import relevance, date_groups, DateRankIC
from experiments.research_restart.run_ml_research import PARAMS
from experiments.research_restart.strategy_signals import portfolio_weights
from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest
from quantlab.core.cv import make_folds, assert_no_leakage
from quantlab.core.io import Panel
from quantlab.core.metrics import cross_sectional_ic, max_drawdown

OUT = ROOT / "experiments/research_restart/ranking_research_01"
HEADS = dict(regression_rank="regression", regression_grade="regression",
             lambdarank="lambdarank", rank_xendcg="rank_xendcg")


def main():
    OUT.mkdir()
    old = ROOT / "experiments/research_restart/ml_research_01"
    original = json.loads((old/"registration.json").read_text(encoding="utf-8"))
    configs = [(f"{head}__{mode}", head, mode) for head in HEADS for mode in ["pure","half_momentum"]]
    configs += [("ridge_reference", "ridge_reference", "pure"), ("momentum_reference", "momentum_reference", "pure")]
    registration = dict(date="2026-10-03", purpose="registered loss/label ablation; historical exploration",
        heads=HEADS, configs=configs, costs=[1,2], account_replays=20,
        candidate_configurations=8, prior_candidates_at_least=78, total_candidates_at_least=86,
        continuous_rank="unchanged continuous percentile target", ordinal_target="floor(percentile*10) capped at9",
        ranking_groups="one query per signal date; date-major rows; group sizes after training sample filter",
        early_stopping="common daily mean Spearman RankIC of original continuous label; exclude constant dates; past validation only",
        params=PARAMS, max_rounds=250, patience=30, cv=original["cv"],
        lambdarank_specific=dict(label_gain=list(range(10)), lambdarank_truncation_level=15),
        rank_xendcg_specific="native XE_NDCG objective with built-in relevance gain; not changed to LambdaRank linear gain",
        portfolio="12 targets, every20 sessions, next open; pure and fixed half-momentum ensemble",
        affordability=original["affordability"], constraints=original["constraints"],
        stress="double buy/sell fees AND minimum commission AND slippage, same fixed predictions; no extra model selection",
        references="reuse saved prior Ridge predictions; recompute fixed momentum; same execution rules",
        label_filter="training needs observed finite label; inference only eligible complete causal features",
        limitations=original["limitations"], versions=dict(lightgbm=lgb.__version__),
        source_sha256={f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in [
            "experiments/research_restart/run_ranking_research.py", "experiments/research_restart/ranking_training.py",
            "experiments/research_restart/ml_features.py", "quantlab/core/backtest.py", "quantlab/core/cv.py"]},
        pool_sha256=hashlib.sha256((ROOT/"data/qlib/cn_data_v2/instruments/univ_liquid300.txt").read_bytes()).hexdigest())
    (OUT/"registration.json").write_text(json.dumps(registration, ensure_ascii=False, indent=2), encoding="utf-8")
    journal = (OUT/"trials.jsonl").open("w",encoding="utf-8")
    for name, head, mode in configs:
        journal.write(json.dumps(dict(event="registered", config_id=name, head=head, mode=mode))+"\n")
    journal.flush()
    panel = Panel(ROOT/"data/qlib/cn_data_v2", volume_scale=100.)
    cal = panel.calendar[(panel.calendar >= "2010-01-01") & (panel.calendar <= "2023-12-31")]
    pool = panel.instruments("univ_liquid300")
    mask = pool.mask(cal,pool.codes())
    codes = list(mask.columns[mask.any(axis=0)])
    mask = mask[codes]
    print(f"Registered 8 variants + 2 references, base and double-cost; loading {len(codes)} stocks",flush=True)
    frames = {f: panel.load(f,codes=codes,start=cal[0],end=cal[-1]) for f in ["close","open","high","low","factor","volume"]}
    raw = frames["close"]/frames["factor"]
    amount = frames["close"]*frames["volume"]*100.
    names,X,t,j = ranked_design(factor_frames(frames["close"],frames["open"],frames["high"],frames["low"],raw,amount),mask)
    label = forward_open_return(frames["open"],mask)
    rank_y = (label.rank(axis=1,pct=True)-.5).to_numpy()[t,j].astype(np.float32)
    relative_y = label.sub(label.mean(axis=1),axis=0).to_numpy()[t,j]
    complete = np.isfinite(X).all(axis=1)
    labeled = complete & np.isfinite(rank_y) & np.isfinite(relative_y)
    dates = cal[cal >= "2019-01-01"]
    folds = make_folds(cal,test_start="2019-01-01",test_end="2023-12-31",**registration["cv"])
    assert cal[np.concatenate([np.arange(f.test.start,f.test.stop) for f in folds])].equals(dates)
    predictions = {h: np.full(mask.shape,np.nan) for h in HEADS}
    fits=[]
    (OUT/"models").mkdir()
    for f in folds:
        assert_no_leakage(f,21,5)
        tr = labeled & (t >= f.train.start) & (t < f.train.stop)
        va = labeled & (t >= f.valid.start) & (t < f.valid.stop)
        te = complete & (t >= f.test.start) & (t < f.test.stop)
        assert t[tr].max()+21 < f.valid.start and t[va].max()+21 < f.test.start
        gt,gv = date_groups(t[tr]),date_groups(t[va])
        metric = DateRankIC(rank_y[va],gv)
        print(f.describe(cal),flush=True)
        for head,objective in HEADS.items():
            yr = head == "regression_rank"
            yt,yv = (rank_y[tr],rank_y[va]) if yr else (relevance(rank_y[tr]+.5),relevance(rank_y[va]+.5))
            train = lgb.Dataset(X[tr],label=yt,group=gt,feature_name=names)
            valid = lgb.Dataset(X[va],label=yv,group=gv,reference=train)
            params = dict(PARAMS,objective=objective,metric="None")
            if head == "lambdarank":
                params.update(registration["lambdarank_specific"])
            model = lgb.train(params,train,num_boost_round=250,valid_sets=[valid],feval=metric,
                              callbacks=[lgb.early_stopping(30,verbose=False)])
            predictions[head][t[te],j[te]] = model.predict(X[te])
            path = OUT/"models"/f"fold{f.index}_{head}.txt"
            path.write_text(model.model_to_string(),encoding="utf-8")
            ix = np.flatnonzero(te)
            sampled = ix[np.linspace(0,len(ix)-1,100,dtype=int)]
            restored = lgb.Booster(model_str=path.read_text(encoding="utf-8"))
            err=float(np.max(np.abs(restored.predict(X[sampled])-predictions[head][t[sampled],j[sampled]])))
            assert err < 1e-10
            fits.append(dict(fold=f.index,head=head,split=f.describe(cal),train_samples=int(tr.sum()),
                valid_samples=int(va.sum()),prediction_samples=int(te.sum()),train_groups=len(gt),valid_groups=len(gv),
                last_train_label_date=str(cal[t[tr].max()+21].date()),last_valid_label_date=str(cal[t[va].max()+21].date()),
                rounds=model.best_iteration,valid_rank_ic=metric(model.predict(X[va]),None)[1],
                restored_predictions=100,maximum_restore_error=err))
            print(f"  {head}: rounds={model.best_iteration}, valid RankIC={fits[-1]['valid_rank_ic']:.4f}",flush=True)
    (OUT/"fits.json").write_text(json.dumps(dict(features=names,fits=fits),indent=2),encoding="utf-8")
    volatility=frames["close"].pct_change(fill_method=None).rolling(60,min_periods=60).std()
    momentum=((frames["close"].shift(20)/frames["close"].shift(252)-1)/volatility.where(volatility>0)).where(mask)
    scores={"momentum_reference":momentum.loc[dates].rank(axis=1,pct=True)}
    ridge=pd.read_parquet(old/"predictions_ridge_rank.parquet")
    assert ridge.index.equals(dates) and ridge.columns.tolist()==codes
    scores["ridge_reference"]=ridge.rank(axis=1,pct=True)
    diag=[]
    for head in HEADS:
        p=pd.DataFrame(predictions[head],index=cal,columns=codes).loc[dates]
        assert p.notna().equals(ridge.notna())
        assert (p.iloc[-21:].notna().sum(axis=1)>0).all()
        p.to_parquet(OUT/f"predictions_{head}.parquet")
        ic=cross_sectional_ic(p,label.loc[dates],method="spearman")
        ic.to_csv(OUT/f"rank_ic_{head}.csv")
        diag.append(dict(head=head,mean_rank_ic=float(ic.mean()),coverage=float(p.notna().to_numpy().sum()/mask.loc[dates].to_numpy().sum()),
            year_rank_ic={str(y):float(s.mean()) for y,s in ic.groupby(ic.index.year)},
            fold_rank_ic={str(f.index):float(ic.reindex(f.test_dates(cal)).mean()) for f in folds}))
        scores[head]=p.rank(axis=1,pct=True)
    (OUT/"prediction_diagnostics.json").write_text(json.dumps(diag,indent=2),encoding="utf-8")
    rows=[]
    raw_eval=raw.loc[dates].to_numpy()
    for name,head,mode in configs:
        signal=scores[head] if mode=="pure" else .5*scores[head]+.5*scores["momentum_reference"]
        assert signal.index.equals(dates)
        for multiple in [1,2]:
            cfg=BacktestConfig(spec=PortfolioSpec(top_k=12,n_drop=1,max_weight=.15,signal_lag=1,deal_price="open",
                risk_degree=.95,rebalance_mode="target_weights",participation_limit=.1),
                cost=CostModel(buy_cost=.0005*multiple,sell_cost=.0015*multiple,min_cost=5.*multiple,slippage_bps=5.*multiple),
                initial_cash=100000.,rebalance_every=20,enforce_weight_limit=True,drawdown_limits=(.08,.10))
            def weights(i,score,eligible,held,nav):
                return portfolio_weights(score,eligible & (raw_eval[i]*100 <= nav*.95/12),held,top_k=12)
            result=run_backtest(signal,close_adj=frames["close"],open_adj=frames["open"],factor=frames["factor"],
                amount=amount,eligible=mask,config=cfg,weight_fn=weights)
            error=float(result.cash.iloc[-1]-100000.-result.trades.cash_change_cny.sum()-result.meta["writeoff_recovery_cny"])
            assert result.meta["cash_shortfall_days"]==0 and abs(error)<.01
            assert not (result.trades.date.map(result.drawdown_state).eq(2) & result.trades.adjusted_shares.gt(0)).any()
            pause=result.drawdown_state.index[result.drawdown_state.eq(2)]
            row=dict(config_id=name,cost_multiple=multiple,total_return=float(result.nav.iloc[-1]/100000.-1),
                final_nav_cny=float(result.nav.iloc[-1]),max_drawdown=float(max_drawdown(result.nav)),
                mean_exposure=float(result.weights.sum(axis=1).mean()),mean_holdings=float(result.n_holdings.mean()),
                invested_days=int(result.n_holdings.gt(0).sum()),fees_cny=float(result.trades.fee_cny.sum()),orders=len(result.trades),
                first_pause_date=str(pause[0].date()) if len(pause) else None,
                cash_reconciliation_error=error,accepted=False,
                annual_returns={str(y):float(np.prod(1+s)-1) for y,s in result.returns.groupby(result.returns.index.year)})
            run_dir=OUT/name/f"cost{multiple}"
            run_dir.mkdir(parents=True)
            result.trades.to_csv(run_dir/"trades.csv",index=False)
            pd.DataFrame(dict(nav=result.nav,cash=result.cash,returns=result.returns,exposure=result.weights.sum(axis=1),
                holdings=result.n_holdings,drawdown_state=result.drawdown_state)).to_csv(run_dir/"daily.csv")
            (run_dir/"execution.json").write_text(json.dumps(result.meta,indent=2),encoding="utf-8")
            if head in HEADS:
                affordable=mask.loc[dates] & raw.loc[dates].mul(100).le(result.nav*.95/12,axis=0)
                local_ic=cross_sectional_ic(pd.DataFrame(predictions[head],index=cal,columns=codes).loc[dates].where(affordable),
                    label.loc[dates],method="spearman")
                row["affordable_rank_ic"]=float(local_ic.mean())
            rows.append(row)
            journal.write(json.dumps(dict(event="completed",**row))+"\n")
            journal.flush()
            print(f"{name} cost{multiple}: net={row['total_return']:.2%}, DD={row['max_drawdown']:.2%}, pause={row['first_pause_date']}",flush=True)
    journal.close()
    (OUT/"results.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
    (OUT/"model_manifest.json").write_text(json.dumps({str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((OUT/"models").iterdir())},indent=2),encoding="utf-8")
    print("Completed 20 fitted models, 2000 restored predictions and 20 continuous-account checks",flush=True)


if __name__ == "__main__":
    main()

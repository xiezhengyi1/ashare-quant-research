"""Explicit replay of saved models after correcting reference rank universe."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.research_restart.multitask_portfolio import StrategyAllocation
from experiments.research_restart.strategy_signals import make_signals
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.backtest import BacktestConfig,run_backtest
from quantlab.core.io import Panel
from quantlab.core.metrics import max_drawdown

BASE=ROOT/"experiments/research_restart/multistrategy_research_01"
OUT=ROOT/"experiments/research_restart/multistrategy_research_01_execution_fix"


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-after-flat-sessions',type=int)
    parser.add_argument('--output-name',default='multistrategy_research_01_execution_fix')
    args=parser.parse_args()
    OUT=BASE.parent/args.output_name
    OUT.mkdir()
    registration=json.loads((BASE/"registration.json").read_text(encoding="utf-8"))
    registration.update(replay_correction="momentum percentile in previous reference must use CURRENT eligible pool, not all ever-members",
        source_registration=str(BASE/"registration.json"),models_from=str(BASE/"models"),
        models_retrained=False,configs_or_costs_changed=args.resume_after_flat_sessions is not None,
        risk_policy=dict(resume_after_flat_sessions=args.resume_after_flat_sessions,
                        resume_exposure=.475,resume_trade_on_release=True,reset_operational_peak=True,reset_account_nav=False),
        current_engine_sha256=hashlib.sha256((ROOT/'quantlab/core/backtest.py').read_bytes()).hexdigest(),
        replay_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        model_manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((BASE/"models").iterdir())})
    source_paths={f:ROOT/f for f in registration["source_sha256"]}
    source_paths["experiments/research_restart/run_multistrategy_research.py"]=BASE/"source_run_multistrategy_research.py"
    source_paths["quantlab/core/backtest.py"]=BASE.parent/"multistrategy_research_01_execution_fix/source_backtest_v6.py"
    for f,digest in registration["source_sha256"].items():
        assert hashlib.sha256(source_paths[f].read_bytes()).hexdigest()==digest
    (OUT/"registration.json").write_text(json.dumps(registration,ensure_ascii=False,indent=2),encoding="utf-8")
    panel=Panel(ROOT/"data/qlib/cn_data_v2",volume_scale=100.)
    cal=panel.calendar[(panel.calendar>="2010-01-01")&(panel.calendar<="2023-12-31")]
    pool=panel.instruments("univ_liquid300")
    mask=pool.mask(cal,pool.codes())
    codes=list(mask.columns[mask.any(axis=0)])
    mask=mask[codes]
    frames={f:panel.load(f,codes=codes,start=cal[0],end=cal[-1]) for f in ["close","open","factor","volume"]}
    raw=frames["close"]/frames["factor"]
    amount=frames["close"]*frames["volume"]*100.
    dates=cal[cal>="2019-01-01"]
    rules=make_signals(frames["close"],mask)
    scores={"momentum":rules["risk_scaled_momentum"].loc[dates].where(mask.loc[dates]),
            "low_volatility":rules["low_volatility60"].loc[dates].where(mask.loc[dates]),
            "reversal20":-rules["momentum20"].loc[dates].where(mask.loc[dates])}
    original=ROOT/"experiments/research_restart/ml_research_01"
    old_prediction=pd.read_parquet(original/"predictions_lgb_rank.parquet")
    assert old_prediction.index.equals(dates) and old_prediction.columns.tolist()==codes
    scores["previous_lgb_half_momentum"]=(.5*old_prediction.rank(axis=1,pct=True)+.5*scores["momentum"].rank(axis=1,pct=True))
    for variant in ["return_only","joint_tasks"]:
        scores[variant]=pd.read_parquet(BASE/f"predictions_{variant}_return.parquet")
        assert scores[variant].index.equals(dates) and scores[variant].columns.tolist()==codes
        assert scores[variant].notna().equals(old_prediction.notna())
    arrays={name:score.to_numpy() for name,score in scores.items()}
    rows=[];annual=[];accounts={}
    journal=(OUT/"trials.jsonl").open("w",encoding="utf-8")
    signal=pd.DataFrame(0.,index=dates,columns=codes)
    for name,legs in registration["configs"]:
        for multiple in [1,2]:
            allocation=StrategyAllocation(legs,arrays,raw.loc[dates].to_numpy())
            cfg=BacktestConfig(spec=PortfolioSpec(top_k=12,n_drop=1,max_weight=.15,signal_lag=1,deal_price="open",
                risk_degree=.95,rebalance_mode="target_weights",participation_limit=.1),
                cost=CostModel(buy_cost=.0005*multiple,sell_cost=.0015*multiple,min_cost=5.*multiple,slippage_bps=5.*multiple),
                initial_cash=100000.,rebalance_every=20,enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=args.resume_after_flat_sessions)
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
                resume_count=len(result.meta["resume_events"]),writeoff_loss_cny=float(result.writeoff_loss.sum()),cash_reconciliation_error=error,accepted=False)
            for year in yearly:
                d=result.nav.index[result.nav.index.year==int(year)]
                annual.append(dict(config_id=name,cost_multiple=multiple,year=int(year),return_net=yearly[year],
                    invested_days=int(result.n_holdings.loc[d].gt(0).sum()),mean_exposure=float(result.weights.loc[d].sum(axis=1).mean()),
                    final_nav_cny=float(result.nav.loc[d].iloc[-1])))
            directory=OUT/name/f"cost{multiple}"
            directory.mkdir(parents=True)
            result.trades.to_csv(directory/"trades.csv",index=False)
            pd.DataFrame(dict(nav=result.nav,cash=result.cash,returns=result.returns,exposure=result.weights.sum(axis=1),
                holdings=result.n_holdings,drawdown_state=result.drawdown_state,decision_drawdown=result.decision_drawdown,writeoff_loss=result.writeoff_loss)).to_csv(directory/"daily.csv")
            (directory/"execution.json").write_text(json.dumps(result.meta,indent=2),encoding="utf-8")
            (directory/"strategy_targets.json").write_text(json.dumps(allocation.decisions),encoding="utf-8")
            rows.append(row);accounts[name,multiple]=result.returns
            journal.write(json.dumps(row)+"\n");journal.flush()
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
    print("Completed20 account replays; old reference exactly reproduced; models unchanged",flush=True)


if __name__=="__main__":
    main()

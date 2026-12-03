"""Execute the registered batch: six candidates, validation selection, stress tests."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest
from quantlab.core.cv import make_folds, assert_no_leakage
from quantlab.core.io import Panel
from quantlab.core.metrics import performance_report
from quantlab.paper.strategy_lab import NAMES, build_signals, weight_function

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/autonomous_strategy_20261009"


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    registration = json.loads((OUT / "registration.json").read_text(encoding="utf-8"))
    runs = OUT / "runs"
    runs.mkdir()  # Refuse to overwrite a batch that has already started.
    for name, expected in registration["hashes"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    assert list(NAMES) == registration["candidates"]
    panel = Panel(ROOT / "data/qlib/cn_data_v2", volume_scale=100.)
    calendar = panel.calendar[(panel.calendar >= "2008-01-01") & (panel.calendar <= "2025-12-31")]
    fold, = make_folds(calendar, test_start="2019-01-01", test_end="2026-01-01", valid_span=486,
                       test_span=10000, embargo_days=5, label_horizon=20, min_train=500)
    assert_no_leakage(fold, 20, 5)
    assert registration["fold_positions"] == {k:[getattr(fold,k).start,getattr(fold,k).stop] for k in ("train","valid","test")}
    pool = panel.instruments("univ_liquid300")
    codes = [c for c in pool.codes() if c.startswith(("SH60", "SZ00"))]
    eligible = pool.mask(calendar, codes)
    codes = [c for c in codes if eligible[c].any()]
    eligible = eligible[codes]
    print(f"Loading {len(codes)} historical main-board names, {len(calendar)} dates", flush=True)
    frames = {f:panel.load(f,codes=codes,start=calendar[0],end=calendar[-1]) for f in ("close","open","factor","volume")}
    market = panel.load("close",codes=["SH000300"],start=calendar[0],end=calendar[-1])["SH000300"]
    amount = frames["close"]*frames["volume"]*100
    signals, exposure = build_signals(frames["close"], market, eligible)
    control = registration["control"]
    signals[control] = amount.rolling(60,min_periods=60).median().where(eligible)
    file_hashes = {}
    for code in codes:
        for field in frames:
            path = panel.root / "features" / code.lower() / f"{field}.day.bin"
            file_hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    benchmark_path = panel.root / "features/sh000300/close.day.bin"
    file_hashes[str(benchmark_path.relative_to(ROOT))] = hashlib.sha256(benchmark_path.read_bytes()).hexdigest()
    save_json(OUT/"data_provenance.json", {"codes":codes,"file_hashes":file_hashes,
              "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "valid_dates":fold.describe(calendar),"prior_years_already_explored":True})
    coverage = {name:int((signal.loc[fold.valid_dates(calendar)].notna() & eligible.loc[fold.valid_dates(calendar)]).sum().sum()) for name,signal in signals.items()}
    save_json(OUT/"signal_coverage.json",coverage)
    rows=[]
    yearly_rows=[]
    journal=(OUT/"trials.jsonl").open("x",encoding="utf-8")

    def replay(name, phase, cost_multiplier, lag):
        dates = fold.valid_dates(calendar) if phase == "validation" else fold.test_dates(calendar)
        settings = registration["execution"]
        cfg = BacktestConfig(spec=PortfolioSpec(top_k=12,max_weight=.15,signal_lag=lag,deal_price="open",
            risk_degree=.95,rebalance_mode="target_weights",participation_limit=.1),
            cost=CostModel(buy_cost=.0005*cost_multiplier,sell_cost=.0015*cost_multiplier,min_cost=5*cost_multiplier,
                           slippage_bps=5*cost_multiplier),initial_cash=100000,rebalance_every=20,
            enforce_weight_limit=True,drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
        run_id=f"{phase}_{name}_cost{cost_multiplier}_lag{lag}"
        result=run_backtest(signals[name].loc[dates],close_adj=frames["close"],open_adj=frames["open"],
            factor=frames["factor"],amount=amount,eligible=eligible,config=cfg,
            weight_fn=weight_function(dates,exposure,lag,managed=name=="vol_managed_trend"))
        t=result.trades
        cash_error=float(result.cash.iloc[-1]-100000-t.cash_change_cny.sum()-result.meta["writeoff_recovery_cny"])
        negative_cash=bool(result.cash.lt(-1e-6).any())
        roundtrip=bool(t.duplicated(["date","instrument"]).any())
        assert abs(cash_error)<.01 and not negative_cash and not roundtrip
        assert not (t.date.map(result.drawdown_state).eq(2)&t.adjusted_shares.gt(0)).any()
        net_years=result.returns.groupby(result.returns.index.year).apply(lambda r:float((1+r).prod()-1))
        for year,value in net_years.items():
            yearly_rows.append({"run_id":run_id,"year":int(year),"net_return":value})
        report=performance_report(result.returns,result.nav,turnover=result.turnover,cost=result.cost).to_dict()
        report.pop("sharpe")
        row={"run_id":run_id,"phase":phase,"strategy":name,"cost_multiplier":cost_multiplier,"signal_lag":lag,
            **report,"final_nav":float(result.nav.iloc[-1]),"fees_cny":float(t.fee_cny.sum()),"orders":len(t),
            "paused_days":int(result.drawdown_state.eq(2).sum()),"pause_fraction":float(result.drawdown_state.eq(2).mean()),
            "mean_equity_exposure":float(result.weights.sum(axis=1).mean()),"median_year_return":float(net_years.median()),
            "positive_years":int(net_years.gt(0).sum()),"cash_error":cash_error,"negative_cash":negative_cash,
            "same_day_roundtrip":roundtrip,"first_pause_date":next((str(d.date()) for d in dates[result.drawdown_state.eq(2)]),None)}
        target=runs/run_id;target.mkdir()
        t.to_csv(target/"trades.csv",index=False)
        pd.DataFrame({"nav":result.nav,"cash":result.cash,"returns":result.returns,"risk_state":result.drawdown_state,
            "exposure":result.weights.sum(axis=1),"holdings":result.n_holdings,"blocked_buys":result.blocked_buys,
            "blocked_sells":result.blocked_sells,"writeoff_loss":result.writeoff_loss}).to_csv(target/"daily.csv")
        save_json(target/"execution.json",result.meta)
        rows.append(row);journal.write(json.dumps(row,ensure_ascii=False)+"\n");journal.flush()
        print(f"{len(rows)}/16 {run_id}: return={row['total_return']:.2%} DD={row['max_drawdown']:.2%} paused={row['pause_fraction']:.1%}",flush=True)
        return row

    validation=[replay(name,"validation",1,1) for name in NAMES]
    replay(control,"validation",1,1)
    selection=sorted(validation,key=lambda r:(-r["total_return"],r["strategy"]))[:2]
    finalists=[r["strategy"] for r in selection]
    validation_decisions={r["strategy"]:{
        "positive_return":r["total_return"]>0,"drawdown":abs(r["max_drawdown"])<=.15,
        "pause_fraction":r["pause_fraction"]<=.1,"median_year":r["median_year_return"]>=0} for r in validation}
    save_json(OUT/"selection.json",{"finalists":finalists,"validation_gates":validation_decisions,
        "selected_before_evaluation":True,"failed_validation_cannot_be_rescued_by_test":True})
    for name in finalists+[control]:
        for scenario in registration["execution_scenarios"]:
            replay(name,"evaluation",scenario["cost_multiplier"],scenario["signal_lag"])
    journal.close()
    assert len(rows)==registration["replays"]["total"]
    decisions={}
    control_base=next(r for r in rows if r["phase"]=="evaluation" and r["strategy"]==control and r["cost_multiplier"]==1 and r["signal_lag"]==1)
    for name in NAMES:
        checks=dict(validation_decisions[name]);checks["selected"]=name in finalists
        if name in finalists:
            test=[r for r in rows if r["phase"]=="evaluation" and r["strategy"]==name]
            base=next(r for r in test if r["cost_multiplier"]==1 and r["signal_lag"]==1)
            checks.update({"base_ann_return":base["ann_return"]>=.03,
                "all_scenarios_positive":all(r["total_return"]>0 for r in test),
                "all_scenarios_drawdown":all(abs(r["max_drawdown"])<=.15 for r in test),
                "all_scenarios_pause":all(r["pause_fraction"]<=.1 for r in test),
                "positive_years":base["positive_years"]>=4,"mean_exposure":base["mean_equity_exposure"]>=.1,
                "beats_control":base["total_return"]>control_base["total_return"],
                "cash_reconciliation":all(abs(r["cash_error"])<.01 for r in test),
                "no_negative_cash":all(not r["negative_cash"] for r in test),
                "no_same_day_roundtrip":all(not r["same_day_roundtrip"] for r in test)})
        decisions[name]={"checks":checks,"accepted_for_paper":all(checks.values()),
                         "failed_checks":[k for k,v in checks.items() if not v]}
    pd.DataFrame(rows).to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(yearly_rows).to_csv(OUT/"yearly.csv",index=False)
    save_json(OUT/"decisions.json",decisions)
    print(json.dumps(decisions,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()

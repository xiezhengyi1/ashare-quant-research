"""Independent file-based verification of the completed registered experiment."""
import hashlib
import json
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.io import Panel
from quantlab.paper.broker import SH

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"experiments/autonomous_strategy_20261009"


def main():
    reg=json.loads((OUT/"registration.json").read_text(encoding="utf-8"))
    decisions=json.loads((OUT/"decisions.json").read_text(encoding="utf-8"))
    selection=json.loads((OUT/"selection.json").read_text(encoding="utf-8"))
    comparison=pd.read_csv(OUT/"comparison.csv")
    yearly=pd.read_csv(OUT/"yearly.csv")
    journal=[json.loads(line) for line in (OUT/"trials.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(comparison)==len(journal)==reg["replays"]["total"]==16
    assert comparison.run_id.is_unique
    assert all(r["phase"]=="validation" for r in journal[:7])
    validation=comparison[(comparison.phase=="validation") & comparison.strategy.isin(reg["candidates"])]
    ranked=validation.sort_values(["total_return","strategy"],ascending=[False,True]).head(2).strategy.tolist()
    assert selection["finalists"]==ranked
    assert set(comparison.loc[comparison.phase.eq("evaluation"),"strategy"])==set(ranked+[reg["control"]])
    for name,expected in reg["hashes"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected
    provenance=json.loads((OUT/"data_provenance.json").read_text(encoding="utf-8"))
    for name,expected in provenance["file_hashes"].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected
    assert hashlib.sha256((ROOT/"quantlab/paper/run_strategy_lab.py").read_bytes()).hexdigest()==provenance["runner_sha256"]
    panel=Panel(ROOT/"data/qlib/cn_data_v2",volume_scale=100.)
    verified=[]
    for row in comparison.to_dict("records"):
        folder=OUT/"runs"/row["run_id"]
        daily=pd.read_csv(folder/"daily.csv",index_col=0,parse_dates=True)
        trades=pd.read_csv(folder/"trades.csv",parse_dates=["date"])
        meta=json.loads((folder/"execution.json").read_text(encoding="utf-8"))
        assert daily.index.is_unique and daily.index.is_monotonic_increasing
        assert len(trades)==row["orders"]
        assert not trades.duplicated(["date","instrument"]).any()
        assert not (trades.date.map(daily.risk_state).eq(2)&trades.adjusted_shares.gt(0)).any()
        assert daily.cash.min()>=-1e-6
        assert np.isclose(trades.fee_cny.sum(),row["fees_cny"])
        multiplier=row["cost_multiplier"]
        rates=np.where(trades.adjusted_shares.gt(0),.0005,.0015)*multiplier
        rebuilt_fees=np.maximum(trades.notional_cny*rates,5*multiplier)+trades.notional_cny*.0005*multiplier
        assert np.allclose(rebuilt_fees,trades.fee_cny)
        assert meta["signal_lag"]==row["signal_lag"] and meta["deal_price"]=="open"
        assert meta["drawdown_limits"]==[.08,.10] and meta["resume_after_flat_sessions"] is None
        assert np.isclose(daily.nav.iloc[-1]/100000-1,row["total_return"])
        assert np.isclose((daily.nav/daily.nav.cummax()-1).min(),row["max_drawdown"])
        assert np.isclose(daily.risk_state.eq(2).mean(),row["pause_fraction"])
        # None of this batch's portfolios needs a modeled quote-gap write-off.
        assert daily.writeoff_loss.sum()==0 and meta["writeoff_recovery_cny"]==0
        movements=trades.groupby("date").cash_change_cny.sum().reindex(daily.index,fill_value=0)
        rebuilt_cash=100000+movements.cumsum()
        cash_error=float((rebuilt_cash-daily.cash).abs().max())
        assert cash_error<.01
        held=trades.pivot(index="date",columns="instrument",values="adjusted_shares").reindex(daily.index).fillna(0).cumsum()
        assert held.min().min()>=-1e-5
        prices=panel.load("close",codes=list(held.columns),start=daily.index[0],end=daily.index[-1]).ffill()
        rebuilt_nav=rebuilt_cash+(held*prices).sum(axis=1)
        nav_error=float((rebuilt_nav-daily.nav).abs().max())
        assert nav_error<.01
        cash_before=held.shift(1).fillna(0)
        for trade in trades.itertuples():
            if trade.adjusted_shares<0:
                assert -trade.adjusted_shares<=cash_before.loc[trade.date,trade.instrument]+1e-5
        reconstructed_years=daily.nav.pct_change().fillna(0).groupby(daily.index.year).apply(lambda s:(1+s).prod()-1)
        recorded=yearly.loc[yearly.run_id.eq(row["run_id"])].set_index("year").net_return
        assert np.allclose(reconstructed_years.values,recorded.reindex(reconstructed_years.index).values)
        assert int(reconstructed_years.gt(0).sum())==row["positive_years"]
        assert np.isclose(reconstructed_years.median(),row["median_year_return"])
        assert np.isclose(daily.exposure.mean(),row["mean_equity_exposure"])
        returns=daily.nav.pct_change().dropna()
        periods=(len(returns)-1)/((returns.index[-1]-returns.index[0]).days/365.25)
        annual=(daily.nav.iloc[-1]/daily.nav.iloc[0])**(periods/len(returns))-1
        assert np.isclose(annual,row["ann_return"])
        verified.append({"run_id":row["run_id"],"max_cash_error":cash_error,"max_nav_error":nav_error,
                         "t1_sellable_inventory_verified":True,"fees_verified":True,"yearly_verified":True,
                         "observed_max_execution_weight":meta["max_single_weight_after_execution"],
                         "weight_limit_unresolved_days":meta["weight_limit_unresolved_at_execution_days"]})
    # Recompute every registered decision gate from the persisted run records.
    for name in reg["candidates"]:
        v=validation.loc[validation.strategy.eq(name)].iloc[0]
        checks={"positive_return":v.total_return>0,"drawdown":abs(v.max_drawdown)<=.15,
                "pause_fraction":v.pause_fraction<=.1,"median_year":v.median_year_return>=0,"selected":name in ranked}
        if name in ranked:
            t=comparison.loc[comparison.phase.eq("evaluation") & comparison.strategy.eq(name)]
            b=t.loc[t.cost_multiplier.eq(1)&t.signal_lag.eq(1)].iloc[0]
            c=comparison.loc[comparison.phase.eq("evaluation")&comparison.strategy.eq(reg["control"])&comparison.cost_multiplier.eq(1)&comparison.signal_lag.eq(1)].iloc[0]
            checks.update({"base_ann_return":b.ann_return>=.03,"all_scenarios_positive":t.total_return.gt(0).all(),
                "all_scenarios_drawdown":t.max_drawdown.abs().le(.15).all(),"all_scenarios_pause":t.pause_fraction.le(.1).all(),
                "positive_years":b.positive_years>=4,"mean_exposure":b.mean_equity_exposure>=.1,"beats_control":b.total_return>c.total_return,
                "cash_reconciliation":t.cash_error.abs().lt(.01).all(),"no_negative_cash":(~t.negative_cash).all(),
                "no_same_day_roundtrip":(~t.same_day_roundtrip).all()})
        assert {k:bool(v) for k,v in checks.items()}==decisions[name]["checks"]
        assert all(checks.values())==decisions[name]["accepted_for_paper"]
    state={"checked_at":datetime.now(SH).isoformat()}
    for route in ("health","account","orders","fills"):
        with urllib.request.urlopen("http://127.0.0.1:8766/"+route,timeout=10) as response:
            state[route]=json.load(response)
    assert state["health"]["mode"]=="paper" and state["health"]["broker_connected"] is False
    assert state["account"]["cash"]=="100000.00" and state["account"]["positions"]=={}
    assert state["fills"]==[] and all(o["status"]=="cancelled" for o in state["orders"])
    (OUT/"simulation_state.json").write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding="utf-8")
    result={"checked_at":state["checked_at"],"all_16_verified":True,"data_hashes_verified":len(provenance["file_hashes"]),
        "decision_gates_recomputed":True,"accepted": [n for n,d in decisions.items() if d["accepted_for_paper"]],"runs":verified}
    (OUT/"verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="runs"},ensure_ascii=False))


if __name__=="__main__":
    main()

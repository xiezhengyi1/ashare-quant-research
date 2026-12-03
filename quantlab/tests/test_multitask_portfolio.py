import numpy as np
import pandas as pd
import torch
from experiments.research_restart.multitask_portfolio import SharedMLP, auxiliary_targets, StrategyAllocation


def test_auxiliary_targets_end_at_t_plus_twenty_one():
    dates=pd.bdate_range("2010-01-01",periods=55)
    close=pd.DataFrame(np.linspace(10.,40.,55),index=dates,columns=["A"])
    amount=close*10000
    vol,shock=auxiliary_targets(close,amount)
    np.testing.assert_allclose(vol.iloc[20,0],close.pct_change(fill_method=None).iloc[22:42,0].std())
    np.testing.assert_allclose(shock.iloc[20,0],np.log(amount.iloc[22:42,0].mean()/amount.iloc[1:21,0].mean()))
    assert vol.iloc[-21:].isna().all().all() and shock.iloc[-21:].isna().all().all()


def test_auxiliary_losses_train_shared_parameters():
    torch.manual_seed(42)
    model=SharedMLP(17)
    pred=model(torch.randn(12,17))
    (pred[:,1:]**2).mean().backward()
    assert model.shared[0].weight.grad.abs().sum()>0
    assert pred.shape==(12,3)


def test_strategy_overlap_cap_and_missing_budget_stays_cash():
    score_a=np.zeros((21,4)); score_b=np.zeros((21,4))
    score_a[0]=[4,3,2,1]; score_a[5]=[1,2,3,4]
    score_b[0]=[4,3,2,1]; score_b[5]=[1,2,3,4]
    policy=StrategyAllocation([("a",.5,2),("b",.5,2)],dict(a=score_a,b=score_b),np.ones((21,4))*10)
    w=policy(0,None,np.ones(4,dtype=bool),set(),100000.)
    assert w=={0:.15,1:.15}
    w=policy(5,None,np.ones(4,dtype=bool),set(),100000.)
    assert set(w)=={2,3} and max(w.values())<=.15
    empty=StrategyAllocation([("a",1.,12)],dict(a=score_a),np.ones((21,4))*10000)
    assert empty(0,None,np.ones(4,dtype=bool),set(),100000.)=={}
    assert empty(0,None,np.ones(4,dtype=bool),{1},100000.)=={1:0.}

import numpy as np
import pandas as pd
from quantlab.core.backtest import BacktestConfig,run_backtest
from quantlab.config import CostModel,PortfolioSpec
from quantlab.paper.ledger_audit import audit_ledger


def test_missing_quotes_writeoff_is_rebuilt_and_never_erased():
    dates=pd.bdate_range('2025-01-01',periods=6);codes=['SH600000']
    close=pd.DataFrame([10,10,10,np.nan,np.nan,np.nan],index=dates,columns=codes)
    ones=pd.DataFrame(1.,index=dates,columns=codes)
    cost=CostModel()
    result=run_backtest(ones,close_adj=close,open_adj=close,factor=ones,amount=ones*1e8,
        config=BacktestConfig(spec=PortfolioSpec(max_weight=.5,rebalance_mode='target_weights'),
            cost=cost,initial_cash=100000,rebalance_every=20,delist_confirm_days=2),
        weight_fn=lambda *args:{0:.5})
    audit=audit_ledger(result,close,cost,confirm_sessions=2)
    assert len(audit['writeoffs'])==1
    assert audit['writeoffs'][0]['loss_cny']==50000
    assert result.nav.iloc[-1]<50000

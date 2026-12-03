from quantlab.paper.profit_selection import choose_candidate


def test_selects_highest_worst_cost_return_not_best_backtest():
    row=lambda r:{'net_return':r,'drawdown':-.05,'pause_fraction':0}
    assert choose_candidate({'unstable':[row(.2),row(.01)],'stable':[row(.08),row(.06)]})=='stable'


def test_cash_is_explicit_when_cost_or_risk_rejects_all():
    assert choose_candidate({'loss':[{'net_return':-.01,'drawdown':-.02,'pause_fraction':0}],
        'stopped':[{'net_return':.2,'drawdown':-.1,'pause_fraction':.5}]})=='cash'

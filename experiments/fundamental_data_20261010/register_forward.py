"""Seal the forward protocol and input hashes before any new market outcome."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
signal = json.loads((ROOT/'signal.json').read_text(encoding='utf-8'))
checks = json.loads((ROOT/'filing_checks_complete.json').read_text(encoding='utf-8'))
assert not checks['selected_names_pending_primary_filing_check']
assert {c['symbol'] for c in checks['checks']} == {c['symbol'] for c in signal['selections']}
inputs = [ROOT/'signal.json',ROOT/'snapshot.json',ROOT/'registration.json',ROOT/'filing_checks_complete.json',
          PROJECT/'quantlab/paper/quality_snapshot.py',PROJECT/'quantlab/paper/prospective_quality.py',
          PROJECT/'quantlab/core/backtest_actions.py',PROJECT/'quantlab/core/corporate_actions.py',
          PROJECT/'quantlab/paper/ledger_actions.py',PROJECT/'experiments/research_restart/constraints.json']
inputs += sorted((ROOT/'filings').glob('*.pdf'))
protocol = dict(
    registered_at=datetime.now(timezone.utc).isoformat(),
    status='registered_awaiting_post_registration_market_data',
    experiment='quality_value_fixed_7_forward_60_sessions',
    objective='Test the frozen quality/value basket out of sample; continue the wider maximum-net-return strategy search independently.',
    selection=signal['selections'],initial_cash_cny=100000,
    decision_at=signal['decision_at'],
    activation='Use the first completed exchange session after registration as signal anchor, execute at next session open. Exchange sessions must come from dated market observations; weekdays alone are not a trading calendar.',
    schedule=dict(rebalance_every=20,holding_sessions=60,signal_lag=1,terminal_action='At session age60 close submit zero targets for next open; continue reporting until all exits execute.'),
    sizing='Frozen equal targets 0.95/7, max stock target0.15. Unavailable names remain cash; no replacement or renormalization. Raw shares in lots of100.',
    costs=dict(buy_rate=.0005,sell_rate=.0015,min_fee_cny=5,slippage_bps=5,
               status='Explicit research assumptions, not verified West Securities fee schedule'),
    risk=dict(drawdown_half=.08,drawdown_exit=.10,states_latched=True,research_rejection_drawdown=.15,
              max_stock_target=.15,capacity_fraction_prior_day_amount=.001,T_plus_1=True),
    engine='quantlab.core.backtest_actions, rebalance_every=1; frozen_weights handles research schedule; enforce_weight_limit=True; resume_after_flat_sessions=None',
    corporate_actions='Record and reconcile verified events and adjustment factors before processing affected sessions. A missing quote is not evidence of delisting.',
    controls=['cash at zero interest','CSI300 close-to-close reference over identical dates, clearly labelled non-traded index reference'],
    outcome_metrics=['net_return','max_drawdown','index_excess_return','costs','turnover','exposure','paused_sessions','unfilled_orders','20-session block returns'],
    evaluation='20-session interim reports are diagnostic. At60 sessions retain all costs, losses and blocked exits. One positive episode does not establish persistent profitability; no parameter tuning within this episode.',
    iteration='Any changed scores, universe, timing or risk rules require a newly timestamped experiment. Do not replace the original episode or discard losing trials.',
    data_limits='Other23 ranking-universe names are vendor-only; all7 selected annual values checked against original filings. Annual2025 data deliberately fixed, not latest2026 interim fundamentals. No historical first-vintage panel established.',
    live_trading=False,background_runner_enabled=False,orders_submitted=0,fills=0,
    sha256={str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
with (ROOT/'forward_protocol.json').open('x',encoding='utf-8') as stream:
    json.dump(protocol,stream,ensure_ascii=False,indent=2)
print('Forward protocol sealed with',len(inputs),'input hashes; no trades executed.')

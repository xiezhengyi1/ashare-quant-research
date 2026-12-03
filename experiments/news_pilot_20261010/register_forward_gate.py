import hashlib,json
from datetime import datetime,timezone
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
source=ROOT/'experiments/fundamental_data_20261010/forward_protocol.json'
basket=json.loads(source.read_text(encoding='utf-8'))['selection']
files=[source,ROOT/'quantlab/paper/news_gate.py',ROOT/'quantlab/paper/news_journal.py',
       ROOT/'quantlab/paper/prospective_quality.py',ROOT/'quantlab/core/backtest_actions.py']
protocol=dict(registered_at=datetime.now(timezone.utc).isoformat(),
 experiment='prospective_earnings_permission_vs_fixed_basket_v1',
 status='registered_signal_code_tested_execution_adapter_pending',
 selection=basket,initial_cash_cny=100000,holding_sessions=60,
 control='Same fixed weights and new experiment start;20-session rebalancing;original sealed trial remains separate.',
 candidate='Hold original weight only while verified positive recurring-earnings permission is active;otherwise cash. No redistribution or leverage.',
 event_lifetime_sessions=20,rebalance_every=20,event_changes='At next actual session open after eligible signal close.',
 positive_rule='Lower-bound recurring profit >0 and same-period year-over-year recurring growth lower bound >0. Missing/noncomparable prior value cannot pass.',
 information_rule='Initial disclosure requires checked prior-period event coverage. Revisions must move recurring profit outside the earlier disclosed interval; rounded point estimates require a difference exceeding their rounding unit. Formal results within guidance, translations, unchanged reprints and baseline captures do not restart permission.',
 time_rule='Use first close strictly after actual receipt and completed review, and strictly after date-only source day. Only post-registration receipts;never backfill review or receipt.',
 review_requirements=['PDF hash in journal','source_id and security verified','period and units verified','earlier disclosure chain checked','numeric original-text evidence','first_seen_at and reviewed_at timezone aware','one event_id per economic event/version'],
 initial_baseline_events=13,initial_baseline_activates=False,
 risk=dict(max_weight=.15,gross_limit=.95,drawdown_half=.08,drawdown_permanent_exit=.10,research_dd_ceiling=.15),
 costs=dict(buy=.0005,sell=.0015,min_commission=5,slippage_bps=5),
 validation=['Same observation window and engine for control/candidate','Base and double-cost cases plus one extra session delay','Report cash exposure,trade count,net return,drawdown,turnover and incremental net return','No promotion from synthetic tests or from zero exposure','Require actual prospective sessions;do not label static history as unseen'],
 acceptance='Research candidate only;user measurable goal criteria still pending. Profitability not established.',
 real_trading=False,background_runner=False,
 hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
with (OUT/'forward_gate_protocol.json').open('x',encoding='utf-8') as stream:
    json.dump(protocol,stream,ensure_ascii=False,indent=2)
print(protocol['registered_at'],protocol['status'])

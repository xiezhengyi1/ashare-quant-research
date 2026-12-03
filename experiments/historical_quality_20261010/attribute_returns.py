"""Reconcile each diagnostic return to per-security net cash flow and inventory."""
import json
from pathlib import Path
import pandas as pd
from quantlab.core.io import Panel

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]

def main():
    panel = Panel(ROOT / 'data/qlib/cn_data_v2', volume_scale=100.)
    rows, checks = [], []
    for run in pd.read_csv(OUT / 'results.csv').itertuples():
        trades = pd.read_csv(OUT / 'runs' / run.run / 'trades.csv')
        codes = trades.instrument.unique().tolist()
        close = panel.load('close', codes=codes, start=run.cutoff, end=run.end)
        contributions = []
        for code, group in trades.groupby('instrument'):
            shares = group.adjusted_shares.sum()
            price = float(close[code].iloc[-1])
            assert pd.notna(price)
            value = shares * price
            pnl = float(group.cash_change_cny.sum() + value)
            contributions.append(pnl)
            rows.append(dict(run=run.run, instrument=code, net_pnl=pnl,
                return_contribution=pnl/100000, terminal_value=value,
                fees_including_slippage=float(group.fee_cny.sum())))
        error = abs(sum(contributions) - (run.final_nav - 100000))
        assert error < .01, (run.run, error)
        checks.append(dict(run=run.run, attribution_error_cny=error))
    pd.DataFrame(rows).to_csv(OUT / 'attribution.csv', index=False)
    (OUT / 'attribution_audit.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    result = pd.DataFrame(rows)
    print(result[result.run.str.contains('quality_cost1_lag1')].to_string(index=False))

if __name__ == '__main__':
    main()

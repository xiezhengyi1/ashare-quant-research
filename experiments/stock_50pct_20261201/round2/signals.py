"""Fixed second-round signals; training and frozen single-model scoring."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from quantlab.core.io import Panel

HERE = Path(__file__).resolve().parent
PROVIDER = HERE.parent / 'data_audit/train_csi800_2023_2025'
OUT = HERE / 'outputs'
FOLDS = [('A', '2024-08-31', '2024-09-01', '2024-12-31'),
         ('B', '2025-04-30', '2025-05-01', '2025-08-31'),
         ('C', '2025-08-31', '2025-09-01', '2025-12-31')]
NAMES = ['A_persistent', 'B_absorption', 'C_ridge001', 'C_ridge010']


def rank(x, eligible):
    return x.where(eligible).rank(axis=1, pct=True)


def inputs(provider, end, model=None):
    panel = Panel(provider)
    dates = panel.calendar[panel.calendar <= pd.Timestamp(end)]
    codes = panel.codes('csi800_pit')
    f = panel.load_many(['open', 'close', 'high', 'low', 'volume', 'amount'],
                        market='csi800_pit', codes=codes, end=end)
    membership = panel.instruments('csi800_pit').mask(dates, codes)
    close, amount = f['close'], f['amount']
    active = close.gt(0) & f['volume'].gt(0)
    eligible = membership & active & active.cumsum().ge(120) & amount.rolling(20, min_periods=20).median().ge(50000)
    ret = close.div(close.shift(1)).sub(1).where(active & active.shift(1, fill_value=False))
    median = ret.where(membership & active).median(axis=1)
    excess = np.log1p(ret).sub(np.log1p(median), axis=0)
    position = (2 * close - f['high'] - f['low']).div(f['high'] - f['low'])
    position = position.mask(f['high'].eq(f['low']), 0)
    momentum = excess.shift(5).rolling(60, min_periods=60).sum()
    positive = excess.gt(0).where(excess.notna()).shift(5).rolling(60, min_periods=60).sum()
    a = (rank(momentum, eligible) + rank(positive, eligible)) / 2 if model in (None, NAMES[0]) else pd.DataFrame(index=dates, columns=codes)
    reversal = -excess.shift(1).rolling(3, min_periods=3).sum()
    relative_amount = np.log(amount.div(amount.shift(1).rolling(20, min_periods=20).median()))
    b = rank(reversal, eligible) * rank(relative_amount, eligible) * rank(position, eligible) if model in (None, NAMES[1]) else pd.DataFrame(index=dates, columns=codes)
    raw = [excess.rolling(20, min_periods=20).sum(), excess.rolling(5, min_periods=5).sum(),
           ret.clip(upper=0).pow(2).rolling(20, min_periods=20).mean().pow(.5),
           np.log(amount.rolling(5, min_periods=5).mean().div(amount.shift(5).rolling(20, min_periods=20).mean())),
           position.rolling(5, min_periods=5).mean()]
    x = pd.concat([(2 * rank(v, eligible) - 1).stack().rename(str(i)) for i, v in enumerate(raw)], axis=1)
    x.index.names = ['datetime', 'instrument']
    basic = pd.concat([a.stack().rename(NAMES[0]), b.stack().rename(NAMES[1])], axis=1)
    basic.index.names = ['datetime', 'instrument']
    y = None
    if model is None:
        forward = f['open'].shift(-6).div(f['open'].shift(-1)).sub(1).where(
            f['volume'].shift(-1).gt(0) & f['volume'].shift(-6).gt(0))
        y = (2 * rank(forward, eligible) - 1).stack().rename('label')
        y.index.names = ['datetime', 'instrument']
    return dates, basic, x, y


def fit(x, y, last_signal, lam):
    train = x.join(y).loc['2024-01-01':last_signal].replace([np.inf, -np.inf], np.nan).dropna()
    counts = train.groupby(level='datetime')['label'].transform('size')
    days = train.index.get_level_values('datetime').nunique()
    weights = 1 / (counts.to_numpy() * days)
    values = train[x.columns].to_numpy()
    beta = np.linalg.solve(values.T @ (weights[:, None] * values) + lam * np.eye(len(x.columns)),
                           values.T @ (weights * train.label.to_numpy()))
    return beta, len(train), days


def predict(basic, x, betas):
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    result = basic.reindex(basic.index.union(x.index))
    for name, beta in betas.items():
        result[name] = pd.Series(x.to_numpy() @ beta, index=x.index)
    return result.replace([np.inf, -np.inf], np.nan)


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    dates, basic, x, y = inputs(PROVIDER, '2025-12-31')
    records, oof = {}, []
    for fold, boundary, start, end in FOLDS + [('FINAL', '2025-12-31', None, None)]:
        last = dates[dates <= boundary][-7]
        betas = {}
        records[fold] = {'last_signal': str(last.date()), 'latest_label_open': str(dates[dates.get_loc(last) + 6].date())}
        for name, lam in [('C_ridge001', .01), ('C_ridge010', .10)]:
            beta, rows, days = fit(x, y, last, lam)
            betas[name] = beta
            records[fold][name] = {'lambda': lam, 'coef': beta.tolist(), 'rows': rows, 'days': days}
        if fold != 'FINAL':
            pred = predict(basic, x, betas).loc[start:end]
            pred['fold'] = fold
            oof.append(pred)
        print(f'{fold}: last signal {last.date()}', flush=True)
    pd.concat(oof).sort_index().to_pickle(OUT / 'oof.pkl')
    (OUT / 'fit.json').write_text(json.dumps(records, indent=2), encoding='utf-8')


def score(provider, model, start, end, output):
    _, basic, x, _ = inputs(provider, end, model)
    fit_data = json.loads((OUT / 'fit.json').read_text(encoding='utf-8'))
    if model in NAMES[:2]:
        pred = basic[[model]].loc[start:end].dropna()
    else:
        beta = np.array(fit_data['FINAL'][model]['coef'])
        features = x.loc[start:end].replace([np.inf, -np.inf], np.nan).dropna()
        pred = pd.DataFrame({model: features.to_numpy() @ beta}, index=features.index)
    pred['fold'] = 'TEST'
    pred.to_pickle(output)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('train')
    p = sub.add_parser('score')
    p.add_argument('--provider', type=Path, required=True)
    p.add_argument('--model', choices=NAMES, required=True)
    p.add_argument('--start', required=True)
    p.add_argument('--end', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'train':
        train()
    else:
        score(args.provider, args.model, args.start, args.end, args.output)


if __name__ == '__main__':
    main()

"""Five-phase, training-only continuous-share portfolio diagnostic.

Inputs are the isolated 2023--2025 provider and out-of-fold predictions.
This is not an exchange-lot or corporate-action cash ledger.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.backtest_actions import topk_dropout_weights
from quantlab.core.io import Panel


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
PROVIDER = ROOT / "data_audit/train_csi800_2023_2025"
PREDICTIONS = ROOT / "outputs/oof.pkl"
MODELS = ("lgb", "ridge", "momentum")
CASES = {"base": (5., .0005, 1), "higher_cost": (10., .001, 1), "delay_one_session": (5., .0005, 2)}
STARTING_CASH = 200_000.0
STAMP_DUTY = .0005
TRANSFER = .00001
GROSS = .95
TOP_K = 10
DROP = 2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def band(code):
    code = code.upper()
    return .20 if code.startswith(("SH688", "SZ30")) else .10


def simulate(dates, codes, open_, close, volume, scores, eligible, model, fold, phase, case):
    for frame in (open_, close, volume, scores, eligible):
        assert frame.index.equals(dates) and list(frame.columns) == codes
    commission, slippage, lag = CASES[case]
    opens = open_.where(volume.gt(0)).to_numpy(float)
    closes = close.where(volume.gt(0)).to_numpy(float)
    score_array = scores.to_numpy(float)
    allowed = eligible.to_numpy(bool)
    thresholds = np.array([band(code) for code in codes])
    n = len(codes)
    shares = np.zeros(n)
    last_mark = np.zeros(n)
    pending_forced = np.zeros(n, dtype=bool)
    cash = STARTING_CASH
    daily, trades = [], []
    blocked_missing = blocked_limit = forced_blocked = forced_sold = 0
    for i, date in enumerate(dates):
        day = str(date.date())
        signal_day = i - lag
        valid_open = np.isfinite(opens[i]) & (opens[i] > 0)
        execution_mark = np.where(valid_open, opens[i], last_mark)
        reference = last_mark.copy()
        return_at_open = np.divide(opens[i], reference, out=np.zeros(n), where=valid_open & (reference > 0)) - 1
        buy_blocked = ~valid_open | (reference <= 0) | (return_at_open >= thresholds - .005)
        sell_blocked = ~valid_open | (reference <= 0) | (return_at_open <= -thresholds + .005)
        sold_today = np.zeros(n, dtype=bool)
        if signal_day >= 0:
            pending_forced |= (shares > 0) & ~allowed[signal_day]

            def sell(j, reason, quantity=None):
                nonlocal cash, blocked_missing, blocked_limit, forced_blocked, forced_sold
                if sell_blocked[j]:
                    blocked_missing += int(not valid_open[j] or reference[j] <= 0)
                    blocked_limit += int(valid_open[j] and reference[j] > 0)
                    forced_blocked += int(reason == "forced")
                    return
                quantity = shares[j] if quantity is None else min(quantity, shares[j])
                value = quantity * opens[i, j]
                charge = commission + value * (slippage + STAMP_DUTY + TRANSFER)
                cash += value - charge
                shares[j] -= quantity
                if shares[j] == 0:
                    pending_forced[j] = False
                sold_today[j] = True
                forced_sold += int(reason == "forced")
                trades.append(dict(date=day, signal_date=str(dates[signal_day].date()), code=codes[j],
                    side="sell", reason=reason, adjusted_shares=quantity, adjusted_price=opens[i, j],
                    notional=value, commission=commission, slippage=value*slippage,
                    stamp_duty=value*STAMP_DUTY, transfer_fee=value*TRANSFER, fee=charge))

            for j in np.flatnonzero((shares > 0) & pending_forced):
                sell(j, "forced")

            if signal_day % 5 == phase:
                target_value = GROSS * (cash + float(np.dot(shares, execution_mark))) / TOP_K
                current_eligibility = allowed[signal_day] & ~sold_today
                rank_score = np.where(current_eligibility, score_array[signal_day], np.nan)
                protected = (shares > 0) & ~pending_forced & ~np.isfinite(rank_score)
                held = set(np.flatnonzero((shares > 0) & ~pending_forced & ~protected).tolist())
                available_slots = TOP_K - int(((shares > 0) & pending_forced).sum()) - int(protected.sum())
                if np.isfinite(rank_score).any():
                    choice = topk_dropout_weights(rank_score, current_eligibility, held,
                                                  top_k=available_slots, n_drop=DROP)
                    selected = set(choice)
                else:
                    selected = held
                selected.update(np.flatnonzero(protected).tolist())
                for j in sorted(held - selected):
                    sell(j, "rotation")
                candidate = [j for j in selected if shares[j] == 0 and not sold_today[j]]
                candidate.sort(key=lambda j: (-rank_score[j], j))
                candidate = candidate[:max(0, TOP_K - int((shares > 0).sum()))]
                kept = sorted(j for j in selected if shares[j] > 0 and not pending_forced[j])
                for j in kept:
                    excess = shares[j] * execution_mark[j] - target_value
                    if excess > 1e-8:
                        sell(j, "rebalance", excess / execution_mark[j])
                for j in kept + candidate:
                    if sold_today[j]:
                        continue
                    needed = target_value - shares[j] * execution_mark[j]
                    if needed <= 1e-8:
                        continue
                    if buy_blocked[j]:
                        blocked_missing += int(not valid_open[j] or reference[j] <= 0)
                        blocked_limit += int(valid_open[j] and reference[j] > 0)
                        continue
                    current_value = float(np.dot(shares, execution_mark))
                    current_nav = cash + current_value
                    variable = slippage + TRANSFER
                    cash_limit = (cash - commission) / (1 + variable)
                    gross_limit = (GROSS * (current_nav - commission) - current_value) / (1 + GROSS * variable)
                    value = min(needed, cash_limit, gross_limit)
                    if value <= 1e-8:
                        continue
                    quantity = value / opens[i, j]
                    charge = commission + value * variable
                    cash -= value + charge
                    reason = "rebalance" if shares[j] > 0 else "rotation"
                    shares[j] += quantity
                    trades.append(dict(date=day, signal_date=str(dates[signal_day].date()), code=codes[j],
                        side="buy", reason=reason, adjusted_shares=quantity, adjusted_price=opens[i, j],
                        notional=value, commission=commission, slippage=value*slippage, stamp_duty=0.,
                        transfer_fee=value*TRANSFER, fee=charge))
        last_mark = np.where(np.isfinite(closes[i]) & (closes[i] > 0), closes[i], last_mark)
        value = float(np.dot(shares, last_mark))
        nav = cash + value
        assert cash >= -1e-7 and (shares >= 0).all() and np.isfinite(nav)
        daily.append(dict(date=day, model=model, fold=fold, phase=phase, case=case,
                          nav=nav, cash=cash, market_value=value, holdings=int((shares > 0).sum())))
    frame = pd.DataFrame(daily)
    peak = np.maximum.accumulate(np.r_[STARTING_CASH, frame.nav.to_numpy()])[1:]
    result = dict(model=model, fold=fold, phase=phase, case=case,
                  first_date=str(dates[0].date()), last_date=str(dates[-1].date()),
                  net_return=float(frame.nav.iloc[-1] / STARTING_CASH - 1),
                  max_drawdown=float(np.min(frame.nav.to_numpy() / peak - 1)),
                  final_nav=float(frame.nav.iloc[-1]), trades=len(trades),
                  total_fee=float(sum(row["fee"] for row in trades)),
                  ending_holdings=int((shares > 0).sum()),
                  mean_cash_fraction=float((frame.cash / frame.nav).mean()),
                  blocked_missing=blocked_missing, blocked_limit_proxy=blocked_limit,
                  forced_exits=forced_sold, forced_exit_blocked=forced_blocked)
    assert len({(row["date"], row["code"], row["side"]) for row in trades}) == len(trades)
    return result, daily, [dict(model=model, fold=fold, phase=phase, case=case, **row) for row in trades]


def pool_benchmark(close, eligible):
    mark = close.ffill()
    daily = mark.div(mark.shift()).sub(1).where(eligible.shift(1, fill_value=False)).mean(axis=1).fillna(0.)
    return float((1 + daily).prod() - 1)


def run_single_fold(predictions, open_, close, volume, eligible, model, fold, phase=0, case="base"):
    """Run a locked score column and fold on caller-supplied, time-bounded frames.

    ``predictions`` is indexed by (datetime, instrument), with ``model`` and
    ``fold`` columns. ``eligible`` is the complete daily qualification mask,
    not merely the subset of instruments having finite predictions.
    """
    sample = predictions.loc[predictions.fold == fold]
    observed = sample.index.get_level_values("datetime")
    dates = open_.loc[observed.min():observed.max()].index
    codes = list(open_.columns)
    assert set(sample.index.get_level_values("instrument")).issubset(codes)
    scores = sample[model].unstack("instrument").reindex(index=dates, columns=codes)
    return simulate(dates, codes, open_.loc[dates], close.loc[dates], volume.loc[dates], scores,
                    eligible.loc[dates, codes], model, fold, phase, case)


def main():
    predictions = pd.read_pickle(PREDICTIONS)
    assert predictions.index.names == ["datetime", "instrument"] and predictions.index.is_unique
    assert set(MODELS).issubset(predictions.columns) and "fold" in predictions.columns
    assert predictions.index.get_level_values("datetime").max() <= pd.Timestamp("2025-12-31")
    panel = Panel(PROVIDER)
    assert panel.calendar.max() <= pd.Timestamp("2025-12-31")
    codes = panel.codes("csi800_pit")
    first = panel.calendar.min()
    last = predictions.index.get_level_values("datetime").max()
    open_ = panel.load("open", codes=codes, start=first, end=last, use_cache=False)
    close = panel.load("close", codes=codes, start=first, end=last, use_cache=False)
    volume = panel.load("volume", codes=codes, start=first, end=last, use_cache=False)
    amount = panel.load("amount", codes=codes, start=first, end=last, use_cache=False)
    membership = panel.instruments("csi800_pit").mask(close.index, codes)
    observed = close.gt(0) & volume.gt(0)
    eligibility = observed & observed.cumsum().ge(120) & amount.rolling(20, min_periods=20).median().ge(50_000) & membership
    rows, daily_rows, trade_rows = [], [], []
    for fold in ("A", "B", "C"):
        sample = predictions.loc[predictions.fold == fold]
        observed_dates = sample.index.get_level_values("datetime")
        dates = open_.loc[observed_dates.min():observed_dates.max()].index
        fold_eligibility = eligibility.loc[dates]
        assert fold_eligibility.any(axis=1).all()
        score_rows = pd.Series(True, index=sample.index).unstack("instrument").reindex(index=dates, columns=codes).fillna(False).astype(bool)
        assert not (score_rows & ~fold_eligibility).any().any()
        opens = open_.loc[dates]
        closes = close.loc[dates]
        fold_volume = volume.loc[dates]
        benchmark = pool_benchmark(closes.where(fold_volume.gt(0)), fold_eligibility)
        for model in MODELS:
            scores = sample[model].unstack("instrument").reindex(index=dates, columns=codes)
            for phase in range(5):
                for case in CASES:
                    result, days, trades = simulate(dates, codes, opens, closes, fold_volume, scores, fold_eligibility, model, fold, phase, case)
                    result["pool_benchmark_return"] = benchmark
                    rows.append(result)
                    daily_rows.extend(days)
                    trade_rows.extend(trades)
        print(f"completed fold {fold}: {len(dates)} dates, {len(rows)} runs", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "training_runs.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(OUT / "training_daily.csv", index=False)
    pd.DataFrame(trade_rows).to_csv(OUT / "training_trades.csv", index=False)
    by_fold = runs.loc[runs.case.eq("base")].groupby(["model", "fold"], as_index=False).net_return.median()
    by_fold.to_csv(OUT / "training_fold_medians.csv", index=False)
    ranking = by_fold.groupby("model", as_index=False).net_return.median().rename(columns={"net_return": "median_fold_return"})
    tie_order = {"ridge": 0, "momentum": 1, "lgb": 2}
    ranking["tie_order"] = ranking.model.map(tie_order)
    ranking = ranking.sort_values(["median_fold_return", "tie_order"], ascending=[False, True], kind="stable")
    ranking.to_csv(OUT / "training_model_ranking.csv", index=False)
    outputs = ["training_runs.csv", "training_daily.csv", "training_trades.csv", "training_fold_medians.csv", "training_model_ranking.csv"]
    manifest = dict(level="training_continuous_adjusted_share_diagnostic", rows=len(runs), models=list(MODELS),
        folds=["A", "B", "C"], phases=list(range(5)), cases=CASES, oof_sha256=sha(PREDICTIONS),
        provider_manifest_sha256=sha(ROOT / "data_audit/train_manifest.json"), script_sha256=sha(Path(__file__)),
        outputs={name: sha(OUT / name) for name in outputs})
    (OUT / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(ranking.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

"""Replay earnings forecast sentiment against its same-universe baseline."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...round2.book import CONFIG, prepare, read_events
from ...round2.share_book import run_share_portfolio
from ...round3.stock_eval import TRAIN
from ...round8.volume.replay import COLUMNS, FOLDS, FRAMES, METRICS, MODELS, TRAIN_ACTIONS
from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.io import Panel

HERE = Path(__file__).resolve().parent
PROFIT = "归属于上市公司股东的净利润"
DIRECTION = dict.fromkeys(("预增", "略增", "扭亏", "减亏"), 1)
DIRECTION.update(dict.fromkeys(("预减", "略减", "首亏", "续亏", "增亏"), -1))


def sentiment(forecasts, dates, codes):
    rows = pd.DataFrame(forecasts["records"])
    rows = rows.loc[rows.PREDICT_FINANCE.eq(PROFIT)].copy()
    rows["instrument"] = rows.SECUCODE.str[-2:] + rows.SECUCODE.str[:6]
    rows["disclosed"] = pd.to_datetime(rows.NOTICE_DATE).dt.normalize()
    rows["session"] = dates.searchsorted(rows.disclosed, side="right")
    rows = rows.loc[rows.instrument.isin(codes) & rows.session.lt(len(dates))]
    daily = rows.drop_duplicates(["instrument", "disclosed", "PREDICT_TYPE"]).copy()
    daily["direction"] = daily.PREDICT_TYPE.map(DIRECTION).fillna(0)
    signals = np.sign(daily.groupby(["instrument", "disclosed", "session"]).direction.sum())
    signals = signals.reset_index().sort_values("disclosed")
    signals = signals.drop_duplicates(["instrument", "session"], keep="last")
    signals["session"] = dates[signals.session.to_numpy()]
    sparse = signals.pivot(index="session", columns="instrument", values="direction")
    return sparse.reindex(index=dates, columns=codes).ffill(limit=9).fillna(0)


def score(provider, market, forecasts, end):
    eligible = market["eligible"]
    volume = market["volume"].where(market["volume"].gt(0))
    close = Panel(provider).load_many(
        ["close"], market="csi800_pit", codes=eligible.columns.tolist(), end=end
    )["close"]
    close = close.where(close.gt(0) & volume.notna())
    momentum = close.div(close.shift(20)).sub(1)
    relative_volume = volume.div(volume.shift().rolling(20).mean())
    qualified = eligible & momentum.notna() & relative_volume.notna()
    price_rank = momentum.where(qualified).rank(axis=1, pct=True)
    volume_rank = relative_volume.where(qualified).rank(axis=1, pct=True)
    baseline = 0.8 * price_rank + 0.2 * volume_rank
    overlay = sentiment(forecasts, baseline.index, baseline.columns)
    return {"primary": baseline + .15 * overlay, "control": baseline}, qualified, overlay


def replay(provider, actions, forecasts, windows, models, phases, save_books):
    end = max(last for _, last in windows.values())
    first = min(first for first, _ in windows.values())
    assert pd.Timestamp(forecasts["start"]) <= pd.Timestamp(first) - pd.Timedelta(days=25)
    assert forecasts["end_exclusive"] > end
    market, _ = prepare(provider, end)
    signals, market["eligible"], overlay = score(provider, market, forecasts, end)
    codes = market["eligible"].columns
    events, share_events = read_events(actions, codes)
    if actions.resolve() == TRAIN_ACTIONS.resolve():
        events.extend([
            CashDistribution("SH603056", "2025-06-10", "2025-06-11", "2025-06-11", .144),
            CashDistribution("SZ000538", "2025-09-23", "2025-09-24", "2025-09-24", 1.019),
        ])
    frames = [market[key] for key in FRAMES]
    rows = []
    for fold, (first, last) in windows.items():
        predictions = pd.concat(
            {model: signals[model].loc[first:last].stack().dropna() for model in models}, axis=1
        )
        predictions.index.names = ["datetime", "instrument"]
        predictions["fold"] = fold
        dates = predictions.index.get_level_values("datetime").unique()
        assert dates.equals(market["eligible"].loc[first:last].index)
        eligible = market["eligible"].loc[first:last]
        active = overlay.loc[first:last].where(eligible)
        print(f"{fold}: eligible={int(eligible.values.sum())} "
              f"positive={int(active.gt(0).values.sum())} negative={int(active.lt(0).values.sum())}",
              flush=True)
        cash = [event for event in events if first <= event.record_date <= last]
        shares = [event for event in share_events if first <= event.record_date <= last]
        for model in models:
            for phase in phases:
                result = run_share_portfolio(
                    predictions, *frames, cash, model, fold, phase=phase,
                    config=CONFIG, share_distributions=shares
                )
                trades = result["trades"]
                metrics = result["metrics"]
                rows.append({
                    "model": model, "fold": fold, "phase": phase,
                    **{key: metrics[key] for key in METRICS},
                    "trades": len(trades), "total_fee": float(trades.fee.sum()),
                })
                print(f"{model} {fold} {phase}: {metrics['unresolved_held_actions']} unresolved held actions",
                      flush=True)
                if save_books:
                    output = HERE / "books" / fold / model / str(phase)
                    output.mkdir(parents=True, exist_ok=True)
                    for key in ("daily", "positions", "trades", "dividends",
                                "tax_journal", "share_journal", "unresolved_actions"):
                        result[key].to_csv(output / f"{key}.csv", index=key in ("daily", "positions"))
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, default=TRAIN)
    parser.add_argument("--actions", type=Path, default=TRAIN_ACTIONS)
    parser.add_argument("--forecasts", type=Path, default=HERE / "forecasts_ab.json")
    period = parser.add_mutually_exclusive_group()
    period.add_argument("--folds", choices=FOLDS, nargs="+", default=["A", "B"])
    period.add_argument("--span", metavar=("START", "END"), nargs=2)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--phases", type=int, choices=range(5), nargs="+", default=list(range(5)))
    parser.add_argument("--save-books", action="store_true")
    args = parser.parse_args()
    if args.span:
        first, last = (pd.Timestamp(day).date().isoformat() for day in args.span)
        windows = {f"{first}_{last}": (first, last)}
    else:
        windows = {fold: FOLDS[fold] for fold in args.folds}
    forecasts = json.loads(args.forecasts.read_text(encoding="utf-8"))
    summary = replay(args.provider, args.actions, forecasts, windows, args.models, args.phases, args.save_books)
    summary.to_csv(HERE / f"{''.join(windows).lower()}.csv", index=False)


if __name__ == "__main__":
    main()

"""Full-pool scenarios for a caller-supplied bounded provider and frozen signals."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.io import Panel
from .stock_book import StockConfig
from .strict_share_portfolio import run_share_portfolio


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
TRAIN = ROOT / "data_audit/train_csi800_2023_2025"
HISTORY = ROOT.parents[1] / "data/qlib/cn_data_v2"
ACTIONS = ROOT / "data_audit/eastmoney_ex_dividends_20261130.csv"
CASES = {"base": (5., .0005, 1), "higher_cost": (10., .001, 1), "delay_one_session": (5., .0005, 2)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(provider_path, predictions_path, tag):
    provider_path, predictions_path = Path(provider_path), Path(predictions_path)
    predictions = pd.read_pickle(predictions_path)
    first = predictions.index.get_level_values("datetime").min()
    last = predictions.index.get_level_values("datetime").max()
    assert predictions.index.names == ["datetime", "instrument"] and predictions.index.is_unique
    assert list(predictions.columns) == ["momentum", "fold"] and set(predictions.fold) == {"TEST"}
    panel, train, history_source = Panel(provider_path), Panel(TRAIN), Panel(HISTORY)
    assert panel.calendar.max() == last and train.calendar.max() == pd.Timestamp("2025-12-31")
    codes = panel.codes("csi800_pit")
    assert set(predictions.index.get_level_values("instrument")).issubset(codes)
    fields = ("open", "close", "volume", "factor", "amount")
    history = {field: history_source.load(field, codes=codes, start="2023-01-03", end="2024-12-31", use_cache=False)
               for field in fields}
    current = {field: panel.load(field, codes=codes, start="2025-01-01", end=last, use_cache=False)
               for field in fields}
    frames = {field: pd.concat([history[field], current[field]]) for field in fields}
    membership = panel.instruments("csi800_pit").mask(frames["close"].index, codes)
    observed = frames["close"].gt(0) & frames["volume"].gt(0)
    liquid = frames["amount"].rolling(20, min_periods=20).median().ge(50_000)
    eligible_old = observed & observed.cumsum().ge(120) & liquid & membership
    recent_count = observed.loc["2025-01-02":].cumsum().reindex(index=observed.index)
    eligible = observed & recent_count.ge(120) & liquid & membership
    score_rows = pd.Series(True, index=predictions.index).unstack("instrument").reindex_like(eligible).fillna(False).astype(bool)
    assert not (score_rows & ~eligible).any().any()
    factor = frames["factor"].astype(float)
    opening = frames["open"].astype(float).div(factor).round(2)
    closing = frames["close"].astype(float).div(factor).round(2)
    volume = frames["volume"] * factor * 100.
    reference = frames["close"].astype(float).where(frames["volume"].gt(0)).ffill().shift().div(factor).round(2)
    rate = pd.Series({code: .20 if code.startswith(("SH688", "SH689", "SZ30")) else .10 for code in codes})
    upper = np.floor(reference.mul(1 + rate) * 100 + .5 + 1e-10) / 100
    lower = np.floor(reference.mul(1 - rate) * 100 + .5 + 1e-10) / 100
    actions = pd.read_csv(ACTIONS)
    actions["code"] = actions.SECUCODE.str[-2:] + actions.SECUCODE.str[:6]
    actions["record_date"] = actions.EQUITY_RECORD_DATE.str[:10]
    actions["ex_date"] = actions.EX_DIVIDEND_DATE.str[:10]
    actions = actions.loc[actions.code.isin(codes) & actions.record_date.between(str(first.date()), str(last.date()))
                          & actions.ex_date.between(str(first.date()), str(last.date()))].copy()
    actions["cash_per_share"] = pd.to_numeric(actions.PRETAX_BONUS_RMB, errors="raise") / 10.
    summed = actions.groupby(["code", "record_date", "ex_date"], as_index=False).cash_per_share.sum()
    events = [CashDistribution(row.code, row.record_date, row.ex_date, "2099-12-31", row.cash_per_share)
              for row in summed.itertuples() if row.cash_per_share > 0]
    summaries, dailies, trades, triggered = [], [], [], []
    main_book = None
    for phase in range(5):
        for case, (commission, slip, lag) in CASES.items():
            config = StockConfig(max_weight=.095, gross_limit=.95, commission=commission, slippage=slip, lag=lag)
            book = run_share_portfolio(predictions, opening, closing, volume, factor, eligible, upper, lower,
                                       events, "momentum", "TEST", phase=phase, config=config)
            if phase == 0 and case == "base":
                main_book = book
            positions = book["positions"]
            held = actions.copy()
            held["record_shares"] = [int(positions.loc[pd.Timestamp(row.record_date), row.code]) for row in held.itertuples()]
            held = held.loc[held.record_shares > 0].copy()
            held["phase"], held["case"] = phase, case
            day, orders = book["daily"].reset_index(), book["trades"].copy()
            day["phase"], day["case"] = phase, case
            orders["phase"], orders["case"] = phase, case
            drift = (book["unresolved_actions"].factor_ratio - 1).abs()
            summaries.append(dict(phase=phase, case=case, **book["metrics"], trades=len(orders),
                total_fee=float(orders.fee.sum()), held_action_rows=len(held),
                final_cash=float(book["daily"].cash.iloc[-1]), final_receivable=float(book["daily"].receivable.iloc[-1]),
                factor_flags_over_point_one_percent=int(drift.gt(.001).sum())))
            dailies.append(day)
            trades.append(orders)
            triggered.append(held)
        print(f"completed phase {phase}", flush=True)
    old_book = run_share_portfolio(predictions, opening, closing, volume, factor, eligible_old, upper, lower,
                                   events, "momentum", "TEST", phase=0,
                                   config=StockConfig(max_weight=.095, gross_limit=.95))
    ex_date_events = [CashDistribution(row.code, row.record_date, row.ex_date, row.ex_date, row.cash_per_share)
                      for row in summed.itertuples() if row.cash_per_share > 0]
    early_cash_book = run_share_portfolio(predictions, opening, closing, volume, factor, eligible, upper, lower,
                                          ex_date_events, "momentum", "TEST", phase=0,
                                          config=StockConfig(max_weight=.095, gross_limit=.95))
    payments = []
    for mode, book in (("receivable_unpaid", main_book), ("assume_ex_date_paid", early_cash_book)):
        payments.append(dict(payment_assumption=mode, phase=0, case="base", final_nav=float(book["daily"].nav.iloc[-1]),
            net_return=book["metrics"]["net_return"], trades=len(book["trades"]),
            ending_cash=float(book["daily"].cash.iloc[-1]), ending_receivable=float(book["daily"].receivable.iloc[-1]),
            ending_tax_liability=float(book["daily"].tax_liability.iloc[-1]),
            paid_dividends=float(book["daily"].dividend_cash.sum())))
    differences = eligible_old.loc[first:last].ne(eligible.loc[first:last]).stack()
    differences = differences[differences].rename("different").reset_index()
    differences.columns = ["date", "code", "different"]
    difference_index = pd.MultiIndex.from_frame(differences[["date", "code"]], names=predictions.index.names)
    differences["has_frozen_score"] = difference_index.isin(predictions.index)
    differences["held_at_close"] = [main_book["positions"].loc[row.date, row.code] > 0 for row in differences.itertuples()]
    trade_identity = main_book["trades"].equals(old_book["trades"])
    position_identity = main_book["positions"].equals(old_book["positions"])
    prefix = f"{tag}_share_scenarios"
    tables = dict(summary=pd.DataFrame(summaries), daily=pd.concat(dailies), trades=pd.concat(trades),
                  held_actions=pd.concat(triggered), warmup_differences=differences,
                  payment_sensitivity=pd.DataFrame(payments),
                  payment_early_daily=early_cash_book["daily"].reset_index(),
                  payment_early_trades=early_cash_book["trades"])
    for name, table in tables.items():
        table.to_csv(OUT / f"{prefix}_{name}.csv", index=False)
    data_sha = {name: hashlib.sha256(np.ascontiguousarray(frame.to_numpy()).tobytes()).hexdigest()
                for name, frame in frames.items()}
    manifest = dict(status="provisional; frozen strategy; supplied action data and board-proxy limits not fully verified",
        first=str(first.date()), last=str(last.date()), codes=len(codes), rows=len(summaries), cases=CASES,
        limits="board proxy; ST and exceptional sessions not verified",
        dividends="third-party cash events; unknown payment dates deferred to 2099-12-31",
        shares="integer; non-cash corporate actions not modeled", provider_path=str(provider_path),
        warmup_comparison=dict(differing_stock_days=len(differences), differing_codes=int(differences.code.nunique()),
            scored=int(differences.has_frozen_score.sum()), held_at_close=int(differences.held_at_close.sum()),
            main_phase_trades_identical=trade_identity, main_phase_positions_identical=position_identity),
        predictions_sha256=sha(predictions_path), actions_sha256=sha(ACTIONS), engine_sha256=sha(OUT / "strict_share_portfolio.py"),
        script_sha256=sha(Path(__file__)), provider_calendar_sha256=sha(provider_path / "calendars/day.txt"),
        membership_sha256=sha(provider_path / "instruments/csi800_pit.txt"), market_frame_sha256=data_sha,
        outputs={f"{prefix}_{name}.csv": sha(OUT / f"{prefix}_{name}.csv") for name in tables})
    (OUT / f"{prefix}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    main(args.provider, args.predictions, args.tag)

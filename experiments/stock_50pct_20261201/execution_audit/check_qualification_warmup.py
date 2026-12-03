"""Compare 2025-only and 2023-onward qualification, including held decisions."""

import hashlib
import json

import numpy as np
import pandas as pd

from quantlab.core.fund_dividends import CashDistribution
from quantlab.core.io import Panel
from .run_legacy_share_holdout import ACTIONS, OUT, PREDICTIONS, PROVIDER, sha
from .stock_book import StockConfig
from .strict_share_portfolio import run_share_portfolio


def main():
    predictions = pd.read_pickle(PREDICTIONS)
    first = predictions.index.get_level_values("datetime").min()
    last = predictions.index.get_level_values("datetime").max()
    panel = Panel(PROVIDER)
    assert last == panel.calendar.max() == pd.Timestamp("2026-09-29")
    codes = panel.codes("csi800_pit")
    frames = {name: panel.load(name, codes=codes, start="2023-01-03", end=last, use_cache=False)
              for name in ("open", "close", "volume", "factor", "amount")}
    membership = panel.instruments("csi800_pit").mask(frames["close"].index, codes)
    observed = frames["close"].gt(0) & frames["volume"].gt(0)
    liquid = frames["amount"].rolling(20, min_periods=20).median().ge(50_000)
    old = observed & observed.cumsum().ge(120) & liquid & membership
    recent_count = observed.loc["2025-01-02":].cumsum().reindex(index=observed.index)
    recent = observed & recent_count.ge(120) & liquid & membership
    old, recent = old.loc[first:last], recent.loc[first:last]
    diff = old.ne(recent)
    rows = diff.stack()
    rows = rows[rows].rename("different").reset_index()
    rows.columns = ["date", "code", "different"]
    rows["older_history_eligible"] = [bool(old.loc[row.date, row.code]) for row in rows.itertuples()]
    rows["scoring_warmup_eligible"] = [bool(recent.loc[row.date, row.code]) for row in rows.itertuples()]
    actual = pd.read_csv(OUT / "holdout_2026-09-29_provisional_positions.csv", parse_dates=["date"]).set_index("date")
    rows["held_at_close"] = [bool(row.code in actual.columns and actual.loc[row.date, row.code] > 0)
                             for row in rows.itertuples()]
    row_index = pd.MultiIndex.from_frame(rows[["date", "code"]], names=predictions.index.names)
    rows["has_frozen_score"] = row_index.isin(predictions.index)
    output = OUT / "holdout_2026-09-29_qualification_warmup_differences.csv"
    rows.to_csv(output, index=False)

    factor = frames["factor"]
    opening = frames["open"].div(factor).round(2)
    closing = frames["close"].div(factor).round(2)
    volume = frames["volume"] * factor * 100.
    reference = frames["close"].where(frames["volume"].gt(0)).ffill().shift().div(factor).round(2)
    rate = pd.Series({code: .20 if code.startswith(("SH688", "SH689", "SZ30")) else .10 for code in codes})
    upper = np.floor(reference.mul(1 + rate) * 100 + .5 + 1e-10) / 100
    lower = np.floor(reference.mul(1 - rate) * 100 + .5 + 1e-10) / 100
    actions = pd.read_csv(ACTIONS)
    actions["code"] = actions.SECUCODE.str[-2:] + actions.SECUCODE.str[:6]
    actions["record_date"], actions["ex_date"] = actions.EQUITY_RECORD_DATE.str[:10], actions.EX_DIVIDEND_DATE.str[:10]
    actions = actions.loc[actions.code.isin(codes) & actions.record_date.between(str(first.date()), str(last.date()))
                          & actions.ex_date.between(str(first.date()), str(last.date()))].copy()
    actions["cash_per_share"] = pd.to_numeric(actions.PRETAX_BONUS_RMB, errors="raise") / 10.
    summed = actions.groupby(["code", "record_date", "ex_date"], as_index=False).cash_per_share.sum()
    events = [CashDistribution(row.code, row.record_date, row.ex_date, "2099-12-31", row.cash_per_share)
              for row in summed.itertuples() if row.cash_per_share > 0]
    book = run_share_portfolio(predictions, opening, closing, volume, factor, recent, upper, lower, events,
                               "momentum", "TEST", phase=0, config=StockConfig(max_weight=.095, gross_limit=.95))
    previous = pd.read_csv(OUT / "holdout_2026-09-29_provisional_trades.csv")
    pd.testing.assert_frame_equal(book["trades"], previous, check_exact=False, rtol=1e-12, atol=1e-8)
    previous_positions = actual
    pd.testing.assert_frame_equal(book["positions"].loc[:, previous_positions.columns], previous_positions,
                                  check_freq=False, check_names=False)
    assert book["positions"].drop(columns=previous_positions.columns).eq(0).all().all()
    report = dict(first=str(first.date()), last=str(last.date()), pool_codes=len(codes), sessions=len(old),
        differing_stock_days=len(rows), differing_codes=int(rows.code.nunique()),
        differing_dates=int(rows.date.nunique()), with_frozen_score=int(rows.has_frozen_score.sum()),
        held_at_close=int(rows.held_at_close.sum()), main_phase_trades_identical=True,
        main_phase_positions_identical=True, predictions_sha256=sha(PREDICTIONS),
        difference_file_sha256=sha(output), scenario_engine_sha256=sha(OUT / "strict_share_portfolio.py"),
        provider_calendar_sha256=sha(PROVIDER / "calendars/day.txt"),
        membership_sha256=sha(PROVIDER / "instruments/csi800_pit.txt"))
    (OUT / "holdout_2026-09-29_qualification_warmup_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

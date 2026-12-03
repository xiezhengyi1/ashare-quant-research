"""Independent accounting check of the frozen-model provisional 09/29 ledger."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.io import Panel


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
PROVIDER = ROOT.parents[1] / "data/qlib/cn_data_v2"
PREFIX = "holdout_2026-09-29_provisional"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((OUT / f"{PREFIX}_manifest.json").read_text(encoding="utf-8"))
    assert all(sha(OUT / name) == digest for name, digest in manifest["outputs"].items())
    assert sha(ROOT / "outputs/holdout_2026-09-29.pkl") == manifest["inputs"]["predictions"]
    assert sha(ROOT / "data_audit/eastmoney_ex_dividends_20261130.csv") == manifest["inputs"]["action_source"]
    daily = pd.read_csv(OUT / f"{PREFIX}_daily.csv", parse_dates=["date"]).set_index("date")
    positions = pd.read_csv(OUT / f"{PREFIX}_positions.csv", parse_dates=["date"]).set_index("date")
    trades = pd.read_csv(OUT / f"{PREFIX}_trades.csv", parse_dates=["date", "signal_date"])
    held = pd.read_csv(OUT / f"{PREFIX}_held_actions.csv")
    flags = pd.read_csv(OUT / f"{PREFIX}_unresolved_actions.csv")
    dates, codes = daily.index, list(positions.columns)
    assert not trades.duplicated(["date", "code", "side"]).any()
    assert trades.shares.gt(0).all() and trades.shares.eq(trades.shares.astype(int)).all()
    assert all(dates.get_loc(row.date) - dates.get_loc(row.signal_date) == 1 for row in trades.itertuples())
    panel = Panel(PROVIDER)
    assert panel.calendar.max() == dates[-1]
    raw = {name: panel.load(name, codes=codes, start=dates[0], end=dates[-1], use_cache=False)
           for name in ("open", "close", "volume", "factor")}
    opening = raw["open"].div(raw["factor"]).round(2)
    closing = raw["close"].div(raw["factor"]).round(2)
    for row in trades.itertuples():
        assert row.price == opening.loc[row.date, row.code] and raw["volume"].loc[row.date, row.code] > 0
        assert abs(row.notional - row.price * row.shares) < 1e-7
        fee = 5. + row.notional * (.0005 + .00001 + (.0005 if row.side == "sell" else 0.))
        assert abs(row.fee - fee) < 1e-7
        if row.code.startswith("SH688"):
            assert row.shares >= 200 or row.side == "sell" and row.shares == positions.shift(1, fill_value=0).loc[row.date, row.code]
        elif row.side == "buy" or row.shares < positions.shift(1, fill_value=0).loc[row.date, row.code]:
            assert row.shares % 100 == 0
    trades["signed"] = np.where(trades.side.eq("buy"), trades.shares, -trades.shares)
    changes = trades.pivot_table(index="date", columns="code", values="signed", aggfunc="sum").reindex(index=dates, columns=codes).fillna(0.)
    expected_positions = changes.cumsum()
    np.testing.assert_array_equal(expected_positions.to_numpy(), positions.to_numpy())
    sales = trades.loc[trades.side.eq("sell")].pivot_table(index="date", columns="code", values="shares", aggfunc="sum").reindex(index=dates, columns=codes).fillna(0.)
    assert (sales <= positions.shift(1, fill_value=0)).all().all()
    flow = trades.groupby("date").cash_change.sum().reindex(dates, fill_value=0.)
    cash = 200_000. + flow.cumsum() + daily.dividend_cash.cumsum() - daily.tax_paid.cumsum()
    cash_error = float(np.abs(cash - daily.cash).max())
    assert cash_error < 1e-6
    actions = pd.read_csv(ROOT / "data_audit/eastmoney_ex_dividends_20261130.csv")
    actions["code"] = actions.SECUCODE.str[-2:] + actions.SECUCODE.str[:6]
    actions["record_date"] = actions.EQUITY_RECORD_DATE.str[:10]
    actions["ex_date"] = actions.EX_DIVIDEND_DATE.str[:10]
    actions = actions.loc[actions.code.isin(codes) & actions.record_date.between(str(dates[0].date()), str(dates[-1].date()))
                          & actions.ex_date.between(str(dates[0].date()), str(dates[-1].date()))].copy()
    actions["cash_per_share"] = pd.to_numeric(actions.PRETAX_BONUS_RMB, errors="raise") / 10.
    rebuilt = actions[[positions.loc[pd.Timestamp(row.record_date), row.code] > 0 for row in actions.itertuples()]]
    assert len(rebuilt) == len(held)
    gross = sum(positions.loc[pd.Timestamp(row.record_date), row.code] * row.cash_per_share for row in rebuilt.itertuples())
    assert abs(gross - daily.receivable.iloc[-1]) < 1e-7
    payout = pd.DataFrame(0., index=dates, columns=codes)
    for row in actions.itertuples():
        payout.loc[pd.Timestamp(row.ex_date), row.code] += row.cash_per_share
    marks = pd.DataFrame(0., index=dates, columns=codes)
    for i, date in enumerate(dates):
        before = pd.Series(0., index=codes) if i == 0 else marks.iloc[i-1]
        value = closing.loc[date].where(raw["volume"].loc[date].gt(0))
        marks.loc[date] = value.where(value.notna() & value.gt(0), (before - payout.loc[date]).clip(lower=0))
    value = (positions * marks).sum(axis=1)
    value_error = float(np.abs(value - daily.market_value).max())
    nav = cash + daily.receivable + value - daily.tax_liability
    nav_error = float(np.abs(nav - daily.nav).max())
    assert max(value_error, nav_error) < 1e-6
    drift = (flags.factor_ratio - 1).abs()
    report = dict(days=len(dates), trades=len(trades), source_actions_held=len(held),
        gross_cash_dividends=float(gross), max_cash_error=cash_error, max_market_value_error=value_error,
        max_nav_error=nav_error, factor_flags=len(flags), factor_flag_median=float(drift.median()),
        factor_flags_over_point_one_percent=int(drift.gt(.001).sum()), outputs_sha_verified=len(manifest["outputs"]))
    (OUT / f"{PREFIX}_independent_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

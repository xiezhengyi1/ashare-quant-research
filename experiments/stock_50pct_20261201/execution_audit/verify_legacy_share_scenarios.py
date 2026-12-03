"""Independently rebuild the 15 provisional scenario cash and position paths."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.io import Panel
from .run_legacy_share_holdout import ACTIONS, OUT, PREDICTIONS, PROVIDER, sha
from .run_legacy_share_scenarios import PREFIX


def main():
    manifest = json.loads((OUT / f"{PREFIX}_manifest.json").read_text(encoding="utf-8"))
    assert sha(PREDICTIONS) == manifest["predictions_sha256"] and sha(ACTIONS) == manifest["actions_sha256"]
    assert sha(OUT / "strict_share_portfolio.py") == manifest["engine_sha256"]
    assert sha(OUT / "run_legacy_share_scenarios.py") == manifest["script_sha256"]
    assert all(sha(OUT / name) == digest for name, digest in manifest["outputs"].items())
    summary = pd.read_csv(OUT / f"{PREFIX}_summary.csv")
    daily = pd.read_csv(OUT / f"{PREFIX}_daily.csv", parse_dates=["date"])
    trades = pd.read_csv(OUT / f"{PREFIX}_trades.csv", parse_dates=["date", "signal_date"])
    held = pd.read_csv(OUT / f"{PREFIX}_held_actions.csv")
    assert len(summary) == 15 and not summary.duplicated(["phase", "case"]).any()
    assert not trades.duplicated(["phase", "case", "date", "code", "side"]).any()
    panel = Panel(PROVIDER)
    assert panel.calendar.max() == pd.Timestamp("2026-09-29")
    codes = panel.codes("csi800_pit")
    assert len(codes) == manifest["full_pool_codes"]
    frames = {name: panel.load(name, codes=codes, start="2023-01-03", end="2026-09-29", use_cache=False)
              for name in ("open", "close", "volume", "factor", "amount")}
    input_hashes = {name: hashlib.sha256(np.ascontiguousarray(frame.to_numpy()).tobytes()).hexdigest()
                    for name, frame in frames.items()}
    factor = frames["factor"]
    raw_open = frames["open"].div(factor).round(2)
    raw_close = frames["close"].div(factor).round(2)
    source = pd.read_csv(ACTIONS)
    source["code"] = source.SECUCODE.str[-2:] + source.SECUCODE.str[:6]
    source["record_date"] = source.EQUITY_RECORD_DATE.str[:10]
    source["ex_date"] = source.EX_DIVIDEND_DATE.str[:10]
    source = source.loc[source.code.isin(codes) & source.record_date.between("2026-01-05", "2026-09-29")
                        & source.ex_date.between("2026-01-05", "2026-09-29")].copy()
    source["cash_per_share"] = pd.to_numeric(source.PRETAX_BONUS_RMB, errors="raise") / 10.
    checks = []
    for result in summary.itertuples():
        d = daily.loc[(daily.phase == result.phase) & (daily.case == result.case)].sort_values("date").set_index("date")
        fills = trades.loc[(trades.phase == result.phase) & (trades.case == result.case)].copy()
        dates = d.index
        traded_codes = sorted(fills.code.unique())
        lag = 2 if result.case == "delay_one_session" else 1
        commission = 10. if result.case == "higher_cost" else 5.
        slip = .001 if result.case == "higher_cost" else .0005
        assert len(fills) == result.trades
        assert all(dates.get_loc(row.date) - dates.get_loc(row.signal_date) == lag for row in fills.itertuples())
        for row in fills.itertuples():
            assert row.price == raw_open.loc[row.date, row.code] and frames["volume"].loc[row.date, row.code] > 0
            assert row.shares == int(row.shares) and row.shares > 0
            notional = row.price * row.shares
            fee = commission + notional * (slip + .00001 + (.0005 if row.side == "sell" else 0.))
            assert abs(row.notional - notional) < 1e-7 and abs(row.fee - fee) < 1e-7
        fills["signed"] = np.where(fills.side.eq("buy"), fills.shares, -fills.shares)
        changes = fills.pivot_table(index="date", columns="code", values="signed", aggfunc="sum").reindex(index=dates, columns=traded_codes).fillna(0.)
        positions = changes.cumsum()
        sales = fills.loc[fills.side.eq("sell")].pivot_table(index="date", columns="code", values="shares", aggfunc="sum").reindex(index=dates, columns=traded_codes).fillna(0.)
        assert (positions >= 0).all().all() and (sales <= positions.shift(1, fill_value=0)).all().all()
        previous = positions.shift(1, fill_value=0.)
        for row in fills.itertuples():
            star = row.code.startswith(("SH688", "SH689"))
            if star:
                assert row.shares >= 200 or (row.side == "sell" and row.shares == previous.loc[row.date, row.code])
            elif row.side == "buy" or row.shares < previous.loc[row.date, row.code]:
                assert row.shares % 100 == 0
        rotations = fills.loc[fills.reason.eq("rotation") & fills.side.eq("sell")].groupby("date").size()
        assert rotations.le(2).all()
        cash = 200_000. + fills.groupby("date").cash_change.sum().reindex(dates, fill_value=0.).cumsum() + d.dividend_cash.cumsum() - d.tax_paid.cumsum()
        cash_error = float(np.abs(cash - d.cash).max())
        event_rows = source.loc[source.code.isin(traded_codes)]
        triggered = event_rows[[positions.loc[pd.Timestamp(row.record_date), row.code] > 0 for row in event_rows.itertuples()]]
        assert len(triggered) == len(held.loc[(held.phase == result.phase) & (held.case == result.case)])
        gross = sum(positions.loc[pd.Timestamp(row.record_date), row.code] * row.cash_per_share for row in triggered.itertuples())
        assert abs(gross - d.receivable.iloc[-1]) < 1e-7
        payout = pd.DataFrame(0., index=dates, columns=traded_codes)
        for row in event_rows.itertuples():
            payout.loc[pd.Timestamp(row.ex_date), row.code] += row.cash_per_share
        marks = pd.DataFrame(0., index=dates, columns=traded_codes)
        for i, date in enumerate(dates):
            prior = pd.Series(0., index=traded_codes) if i == 0 else marks.iloc[i-1]
            close = raw_close.loc[date, traded_codes].where(frames["volume"].loc[date, traded_codes].gt(0))
            marks.loc[date] = close.where(close.notna() & close.gt(0), (prior - payout.loc[date]).clip(lower=0))
        value = (positions * marks).sum(axis=1)
        value_error = float(np.abs(value - d.market_value).max())
        nav = cash + d.receivable + value - d.tax_liability
        nav_error = float(np.abs(nav - d.nav).max())
        assert max(cash_error, value_error, nav_error) < 1e-6
        checks.append(dict(phase=result.phase, case=result.case, trades=len(fills), cash_error=cash_error,
                           value_error=value_error, nav_error=nav_error))
    audit = dict(accounts=len(checks), trades=len(trades), max_cash_error=max(x["cash_error"] for x in checks),
        max_market_value_error=max(x["value_error"] for x in checks), max_nav_error=max(x["nav_error"] for x in checks),
        outputs_sha_verified=len(manifest["outputs"]), provider_calendar_sha256=sha(PROVIDER / "calendars/day.txt"),
        membership_sha256=sha(PROVIDER / "instruments/csi800_pit.txt"), market_frame_sha256=input_hashes, accounts_detail=checks)
    (OUT / f"{PREFIX}_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in audit.items() if key not in ("accounts_detail", "market_frame_sha256")}), flush=True)


if __name__ == "__main__":
    main()

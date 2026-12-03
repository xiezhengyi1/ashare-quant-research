"""Reconstruct all integer-share accounts and dividend-tax lots independently."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.io import Panel
from .run_isolated_share_scenarios import ACTIONS, HISTORY, OUT, sha


def verify_account(daily, fills, source, frames, mode, case):
    dates = daily.index
    codes = sorted(fills.code.unique())
    lag = 2 if case == "delay_one_session" else 1
    commission = 10. if case == "higher_cost" else 5.
    slip = .001 if case == "higher_cost" else .0005
    assert not fills.duplicated(["date", "code", "side"]).any()
    assert all(dates.get_loc(row.date) - dates.get_loc(row.signal_date) == lag for row in fills.itertuples())
    factor = frames["factor"].astype(float)
    raw_open = frames["open"].astype(float).div(factor).round(2)
    raw_close = frames["close"].astype(float).div(factor).round(2)
    reference = frames["close"].astype(float).where(frames["volume"].gt(0)).ffill().shift().div(factor).round(2)
    for row in fills.itertuples():
        assert row.price == raw_open.loc[row.date, row.code] and frames["volume"].loc[row.date, row.code] > 0
        assert row.shares == int(row.shares) and row.shares > 0
        rate = .20 if row.code.startswith(("SH688", "SH689", "SZ30")) else .10
        ref = reference.loc[row.date, row.code]
        upper = np.floor(ref * (1 + rate) * 100 + .5 + 1e-10) / 100
        lower = np.floor(ref * (1 - rate) * 100 + .5 + 1e-10) / 100
        assert round(row.price * 100) < round(upper * 100) if row.side == "buy" else round(row.price * 100) > round(lower * 100)
        notional = row.price * row.shares
        fee = commission + notional * (slip + .00001 + (.0005 if row.side == "sell" else 0.))
        assert abs(row.notional - notional) < 1e-7 and abs(row.fee - fee) < 1e-7
        assert abs(row.cash_change - (-notional if row.side == "buy" else notional) + row.fee) < 1e-7
    signed = np.where(fills.side.eq("buy"), fills.shares, -fills.shares)
    changes = fills.assign(signed=signed).pivot_table(index="date", columns="code", values="signed", aggfunc="sum").reindex(index=dates, columns=codes).fillna(0.)
    positions = changes.cumsum()
    previous = positions.shift(1, fill_value=0.)
    sales = fills.loc[fills.side.eq("sell")].pivot_table(index="date", columns="code", values="shares", aggfunc="sum").reindex(index=dates, columns=codes).fillna(0.)
    assert (positions >= 0).all().all() and (sales <= previous).all().all()
    assert positions.gt(0).sum(axis=1).eq(daily.holdings).all()
    for row in fills.itertuples():
        if row.code.startswith(("SH688", "SH689")):
            assert row.shares >= 200 or (row.side == "sell" and row.shares == previous.loc[row.date, row.code])
        elif row.side == "buy" or row.shares < previous.loc[row.date, row.code]:
            assert row.shares % 100 == 0
    rotations = fills.loc[fills.reason.eq("rotation") & fills.side.eq("sell")].groupby("date").size()
    assert rotations.le(2).all()
    lots = {code: [] for code in codes}
    pieces = []
    for row in fills.sort_values(["date", "side"], ascending=[True, False], kind="stable").itertuples():
        if row.side == "buy":
            lots[row.code].append(dict(acquired=row.date, remaining=row.shares))
        else:
            remaining = row.shares
            for lot in lots[row.code]:
                part = min(remaining, lot["remaining"])
                if part:
                    pieces.append(dict(code=row.code, acquired=lot["acquired"], sold=row.date, shares=part))
                lot["remaining"] -= part
                remaining -= part
                if not remaining:
                    break
            assert remaining == 0
    for code, entries in lots.items():
        pieces.extend(dict(code=code, acquired=lot["acquired"], sold=None, shares=lot["remaining"])
                      for lot in entries if lot["remaining"])
    distributions = pd.Series(0., index=dates)
    receivable, paid, liability = distributions.copy(), distributions.copy(), distributions.copy()
    events = source.loc[source.code.isin(codes) & source.cash_per_share.gt(0)]
    payout = pd.DataFrame(0., index=dates, columns=codes)

    def tax_rate(acquired, day):
        return .2 if day <= acquired + pd.DateOffset(months=1) else .1 if day <= acquired + pd.DateOffset(years=1) else 0.

    for event in events.itertuples():
        record, ex = pd.Timestamp(event.record_date), pd.Timestamp(event.ex_date)
        pay = ex if mode == "ex_date" else pd.Timestamp("2099-12-31")
        payout.loc[ex, event.code] += event.cash_per_share
        entitled = [piece for piece in pieces if piece["code"] == event.code and piece["acquired"] <= record
                    and (piece["sold"] is None or piece["sold"] > record)]
        gross = sum(piece["shares"] for piece in entitled) * event.cash_per_share
        receivable.loc[(dates >= ex) & (dates < pay)] += gross
        if pay in dates:
            distributions.loc[pay] += gross
        for piece in entitled:
            amount = piece["shares"] * event.cash_per_share
            sold = piece["sold"]
            settlement = max(sold, pay) if sold is not None else None
            if settlement is not None and settlement <= dates[-1]:
                paid.loc[dates[dates.searchsorted(settlement)]] += amount * tax_rate(piece["acquired"], sold)
            for day in dates[dates >= ex]:
                if settlement is not None and day >= settlement:
                    continue
                tax_day = day if sold is None or day < sold else sold
                liability.loc[day] += amount * tax_rate(piece["acquired"], tax_day)
    flow = fills.groupby("date").cash_change.sum().reindex(dates, fill_value=0.)
    cash = 200_000. + flow.cumsum() + distributions.cumsum() - paid.cumsum()
    marks = pd.DataFrame(0., index=dates, columns=codes)
    for i, day in enumerate(dates):
        prior = pd.Series(0., index=codes) if i == 0 else marks.iloc[i-1]
        close = raw_close.loc[day, codes].where(frames["volume"].loc[day, codes].gt(0))
        marks.loc[day] = close.where(close.notna() & close.gt(0), (prior - payout.loc[day]).clip(lower=0))
    value = (positions * marks).sum(axis=1)
    nav = cash + receivable + value - liability
    errors = {}
    expected = dict(cash=cash, receivable=receivable, dividend_cash=distributions, tax_paid=paid,
                    tax_liability=liability, market_value=value, nav=nav)
    for name, values in expected.items():
        errors[name] = float(np.abs(values.to_numpy() - daily[name].to_numpy()).max())
        assert errors[name] < 1e-6, (name, errors[name])
    return dict(trades=len(fills), max_errors=errors, final_nav=float(nav.iloc[-1]))


def main(provider_path, predictions_path, tag):
    provider_path, predictions_path = Path(provider_path), Path(predictions_path)
    prefix = f"{tag}_share_scenarios"
    manifest = json.loads((OUT / f"{prefix}_manifest.json").read_text(encoding="utf-8"))
    assert sha(predictions_path) == manifest["predictions_sha256"] and sha(ACTIONS) == manifest["actions_sha256"]
    assert sha(OUT / "strict_share_portfolio.py") == manifest["engine_sha256"]
    assert sha(OUT / "run_isolated_share_scenarios.py") == manifest["script_sha256"]
    assert all(sha(OUT / name) == value for name, value in manifest["outputs"].items())
    assert sha(provider_path / "calendars/day.txt") == manifest["provider_calendar_sha256"]
    assert sha(provider_path / "instruments/csi800_pit.txt") == manifest["membership_sha256"]
    panel, history = Panel(provider_path), Panel(HISTORY)
    codes = panel.codes("csi800_pit")
    assert len(codes) == manifest["codes"]
    fields = ("open", "close", "volume", "factor", "amount")
    frames = {field: pd.concat([history.load(field, codes=codes, start="2023-01-03", end="2024-12-31", use_cache=False),
                                panel.load(field, codes=codes, start="2025-01-01", end=manifest["last"], use_cache=False)])
              for field in fields}
    for name, frame in frames.items():
        assert hashlib.sha256(np.ascontiguousarray(frame.to_numpy()).tobytes()).hexdigest() == manifest["market_frame_sha256"][name]
    factor = frames["factor"].astype(float)
    raw_prices = [frames[name].astype(float).div(factor).round(2).to_numpy() for name in ("open", "close")]
    price_fen_error = max(float(np.nanmax(np.abs(value * 100 - np.rint(value * 100)))) for value in raw_prices)
    assert price_fen_error < 1e-7
    reference = frames["close"].astype(float).where(frames["volume"].gt(0)).ffill().shift().div(factor).round(2)
    rate = pd.Series({code: .20 if code.startswith(("SH688", "SH689", "SZ30")) else .10 for code in codes})
    limits = [np.floor(reference.mul(1 + sign * rate) * 100 + .5 + 1e-10).to_numpy() / 100 for sign in (1, -1)]
    limit_fen_error = max(float(np.nanmax(np.abs(value * 100 - np.rint(value * 100)))) for value in limits)
    assert limit_fen_error < 1e-7
    summary = pd.read_csv(OUT / f"{prefix}_summary.csv")
    daily = pd.read_csv(OUT / f"{prefix}_daily.csv", parse_dates=["date"])
    trades = pd.read_csv(OUT / f"{prefix}_trades.csv", parse_dates=["date", "signal_date"])
    assert len(summary) == 15 and not summary.duplicated(["phase", "case"]).any()
    actions = pd.read_csv(ACTIONS)
    actions["code"] = actions.SECUCODE.str[-2:] + actions.SECUCODE.str[:6]
    actions["record_date"], actions["ex_date"] = actions.EQUITY_RECORD_DATE.str[:10], actions.EX_DIVIDEND_DATE.str[:10]
    actions = actions.loc[actions.code.isin(codes) & actions.record_date.between(manifest["first"], manifest["last"])
                          & actions.ex_date.between(manifest["first"], manifest["last"])].copy()
    actions["cash_per_share"] = pd.to_numeric(actions.PRETAX_BONUS_RMB, errors="raise") / 10.
    checks = []
    for row in summary.itertuples():
        d = daily.loc[(daily.phase == row.phase) & (daily.case == row.case)].sort_values("date").set_index("date")
        fills = trades.loc[(trades.phase == row.phase) & (trades.case == row.case)].copy()
        assert len(fills) == row.trades
        check = verify_account(d, fills, actions, frames, "deferred", row.case)
        assert abs(check["final_nav"] / 200_000. - 1 - row.net_return) < 1e-9
        checks.append(dict(phase=row.phase, case=row.case, **check))
    early_d = pd.read_csv(OUT / f"{prefix}_payment_early_daily.csv", parse_dates=["date"]).set_index("date")
    early_fills = pd.read_csv(OUT / f"{prefix}_payment_early_trades.csv", parse_dates=["date", "signal_date"])
    early = verify_account(early_d, early_fills, actions, frames, "ex_date", "base")
    comparison = pd.read_csv(OUT / f"{prefix}_payment_sensitivity.csv").set_index("payment_assumption")
    assert abs(early["final_nav"] - comparison.loc["assume_ex_date_paid", "final_nav"]) < 1e-6
    assert early["trades"] == comparison.loc["assume_ex_date_paid", "trades"]
    audit = dict(accounts=len(checks), trades=len(trades), payment_sensitivity_verified=True,
        max_account_error=max(max(item["max_errors"].values()) for item in checks),
        max_early_error=max(early["max_errors"].values()), outputs_sha_verified=len(manifest["outputs"]),
        maximum_raw_price_fen_error=price_fen_error, maximum_limit_fen_error=limit_fen_error,
        account_details=checks, payment_early=early)
    (OUT / f"{prefix}_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in audit.items() if key not in ("account_details", "payment_early")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    main(args.provider, args.predictions, args.tag)

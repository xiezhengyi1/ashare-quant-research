"""Reconstruct every training cash and adjusted-share ledger from saved trades."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.core.io import Panel


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
PROVIDER = ROOT / "data_audit/train_csi800_2023_2025"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((OUT / "training_manifest.json").read_text(encoding="utf-8"))
    assert all(digest(OUT / name) == value for name, value in manifest["outputs"].items())
    assert digest(ROOT / "outputs/oof.pkl") == manifest["oof_sha256"]
    assert digest(ROOT / "data_audit/train_manifest.json") == manifest["provider_manifest_sha256"]
    assert digest(OUT / "portfolio_train_diagnostic.py") == manifest["script_sha256"]
    runs = pd.read_csv(OUT / "training_runs.csv")
    daily = pd.read_csv(OUT / "training_daily.csv", parse_dates=["date"])
    trades = pd.read_csv(OUT / "training_trades.csv", parse_dates=["date", "signal_date"])
    keys = ["model", "fold", "phase", "case"]
    assert len(runs) == 135 and not runs.duplicated(keys).any()
    assert len(runs.groupby(["fold", "phase", "case"])) == 45
    assert not trades.duplicated(keys + ["date", "code", "side"]).any()
    assert trades.date.max() <= pd.Timestamp("2025-12-31")
    panel = Panel(PROVIDER)
    assert panel.calendar.max() <= pd.Timestamp("2025-12-31")
    codes = sorted(trades.code.unique())
    open_ = panel.load("open", codes=codes, start=daily.date.min(), end=daily.date.max(), use_cache=False)
    close = panel.load("close", codes=codes, start=daily.date.min(), end=daily.date.max(), use_cache=False)
    volume = panel.load("volume", codes=codes, start=daily.date.min(), end=daily.date.max(), use_cache=False)
    details = []
    for row in runs.itertuples():
        mask = (daily.model == row.model) & (daily.fold == row.fold) & (daily.phase == row.phase) & (daily.case == row.case)
        account = daily.loc[mask].sort_values("date").set_index("date")
        mask = (trades.model == row.model) & (trades.fold == row.fold) & (trades.phase == row.phase) & (trades.case == row.case)
        fills = trades.loc[mask].copy()
        dates = account.index
        traded_codes = sorted(fills.code.unique())
        prices = close.loc[dates, traded_codes].where(volume.loc[dates, traded_codes].gt(0)).ffill().fillna(0.0)
        lag = 2 if row.case == "delay_one_session" else 1
        commission = 10. if row.case == "higher_cost" else 5.
        slip = .001 if row.case == "higher_cost" else .0005
        assert len(fills) == row.trades
        assert all(dates.get_loc(fill.date) - dates.get_loc(fill.signal_date) == lag for fill in fills.itertuples())
        for fill in fills.itertuples():
            assert volume.loc[fill.date, fill.code] > 0
            assert fill.adjusted_price == open_.loc[fill.date, fill.code]
            notional = fill.adjusted_price * fill.adjusted_shares
            assert abs(notional - fill.notional) < 1e-7
            expected_fee = commission + notional * (slip + .00001 + (.0005 if fill.side == "sell" else 0.))
            assert abs(fill.fee - expected_fee) < 1e-7
        fills["signed"] = np.where(fills.side.eq("buy"), fills.adjusted_shares, -fills.adjusted_shares)
        changes = fills.pivot_table(index="date", columns="code", values="signed", aggfunc="sum").reindex(index=dates, columns=traded_codes).fillna(0.)
        positions = changes.cumsum()
        assert (positions >= -1e-7).all().all()
        sales = fills.loc[fills.side.eq("sell")].pivot_table(index="date", columns="code", values="adjusted_shares", aggfunc="sum").reindex(index=dates, columns=traded_codes).fillna(0.)
        assert (sales <= positions.shift(1, fill_value=0.) + 1e-7).all().all()
        fills["flow"] = np.where(fills.side.eq("buy"), -fills.notional, fills.notional) - fills.fee
        cash = 200_000. + fills.groupby("date").flow.sum().reindex(dates, fill_value=0.).cumsum()
        value = (positions * prices).sum(axis=1)
        nav = cash + value
        cash_error = float(np.abs(cash.to_numpy() - account.cash.to_numpy()).max())
        value_error = float(np.abs(value.to_numpy() - account.market_value.to_numpy()).max())
        nav_error = float(np.abs(nav.to_numpy() - account.nav.to_numpy()).max())
        assert max(cash_error, value_error, nav_error) < 1e-6
        assert abs(float(fills.fee.sum()) - row.total_fee) < 1e-6
        details.append(dict(model=row.model, fold=row.fold, phase=row.phase, case=row.case,
                            cash_error=cash_error, value_error=value_error, nav_error=nav_error, trades=len(fills)))
    result = dict(verified_accounts=len(details), verified_trades=len(trades),
                  max_cash_error=max(item["cash_error"] for item in details),
                  max_market_value_error=max(item["value_error"] for item in details),
                  max_nav_error=max(item["nav_error"] for item in details),
                  outputs_sha_verified=len(manifest["outputs"]), accounts=details)
    (OUT / "training_independent_ledger_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "accounts"}), flush=True)


if __name__ == "__main__":
    main()

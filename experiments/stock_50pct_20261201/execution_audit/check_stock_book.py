"""Deterministic, entirely synthetic 2025 checks for the training stock ledger."""

import json

import numpy as np
import pandas as pd

from quantlab.core.fund_dividends import CashDistribution
from .stock_audit import audit_stock_book
from .stock_book import StockConfig, run_stock_book


def run(code, closes, weights, volumes=None, opens=None, limits=None, events=()):
    dates = pd.bdate_range("2025-06-02", periods=len(closes))
    close = pd.DataFrame({code: closes}, index=dates)
    opening = pd.DataFrame({code: closes if opens is None else opens}, index=dates)
    volume = pd.DataFrame({code: [1e6] * len(dates) if volumes is None else volumes}, index=dates)
    target = pd.DataFrame({code: weights}, index=dates)
    bands = pd.DataFrame({code: [.1] * len(dates) if limits is None else limits}, index=dates)
    config = StockConfig(participation=1.0)
    book = run_stock_book(opening, close, volume, target, bands, events, config)
    check = audit_stock_book(book, opening, close, volume, target, bands, events, config)
    return book, check


def main():
    flat, audit = run("SH600000", [10.] * 5, [.05, 0., np.nan, np.nan, np.nan])
    fills = flat["trades"]
    assert fills.date.tolist() == ["2025-06-03", "2025-06-04"]
    assert fills.shares.tolist() == [1000, -1000]
    np.testing.assert_allclose(fills.fee, [10.1, 15.1])
    np.testing.assert_allclose(fills.stamp_duty, [0., 5.])
    np.testing.assert_allclose(fills.transfer_fee, [.1, .1])

    too_small, _ = run("SH688001", [10.] * 5, [.005, np.nan, np.nan, np.nan, np.nan])
    assert too_small["trades"].empty
    star, _ = run("SH688001", [10.] * 5, [.01005, .00005, 0., np.nan, np.nan])
    assert star["trades"].shares.tolist() == [201, -200, -1]

    limit, _ = run("SH600000", [10., 10., 9., 9.1, 9.1], [.05, 0., np.nan, np.nan, np.nan])
    assert limit["trades"].date.tolist() == ["2025-06-03", "2025-06-05"]
    suspension, _ = run("SH600000", [10., 10., np.nan, 10., 10., 10.],
                        [.05, 0., np.nan, np.nan, np.nan, np.nan],
                        [1e6, 1e6, np.nan, 1e6, 1e6, 1e6])
    assert suspension["trades"].date.tolist() == ["2025-06-03", "2025-06-06"]
    unknown, _ = run("SH600000", [10.] * 5, [.05, np.nan, np.nan, np.nan, np.nan],
                     limits=[.1, np.nan, .1, .1, .1])
    assert unknown["trades"].empty

    event = CashDistribution("SH600000", "2025-06-03", "2025-06-04", "2025-06-06", 1.)
    payout, payout_audit = run("SH600000", [10., 10., 9., 9., 9.],
                               [.05, np.nan, 0., np.nan, np.nan], events=[event])
    daily = payout["daily"]
    assert daily.loc["2025-06-04", "receivable"] == 1000.
    assert daily.loc["2025-06-04", "tax_liability"] == 200.
    assert daily.loc["2025-06-06", "tax_paid"] == 200.
    assert daily.loc["2025-06-06", "receivable"] == 0.
    assert abs(daily.loc["2025-06-06", "cash"] - 199775.81) < 1e-8

    ex_suspended, _ = run("SH600000", [10., 10., np.nan, 9., 9., 9.],
                          [.05, np.nan, 0., np.nan, np.nan, np.nan],
                          [1e6, 1e6, np.nan, 1e6, 1e6, 1e6], events=[event])
    assert abs(ex_suspended["daily"].loc["2025-06-04", "nav"] - 199789.9) < 1e-8

    dates = pd.bdate_range("2025-06-02", periods=5)
    close = pd.DataFrame({"SH600000": [10.] * 5, "SH600001": [np.nan, np.nan, np.nan, 8., 8.]}, index=dates)
    volume = close.notna().astype(float).replace(0, np.nan) * 1e6
    targets = pd.DataFrame({"SH600000": [.05, np.nan, np.nan, np.nan, np.nan],
                            "SH600001": [0., np.nan, np.nan, np.nan, np.nan]}, index=dates)
    bands = close * 0 + .1
    config = StockConfig(participation=1.0)
    mixed = run_stock_book(close, close, volume, targets, bands, [], config)
    audit_stock_book(mixed, close, close, volume, targets, bands, [], config)
    assert np.isfinite(mixed["daily"].nav).all() and mixed["trades"].shares.tolist() == [1000]

    close = pd.DataFrame({"SH600000": [10., 10., 12., 12., 12.],
                          "SH600001": [10.] * 5}, index=dates)
    volume = close * 0 + 1e6
    targets = pd.DataFrame({"SH600000": [.3, .3, np.nan, np.nan, np.nan],
                            "SH600001": [0., .3, np.nan, np.nan, np.nan]}, index=dates)
    bands = close * 0 + .1
    bands.loc[dates[2], "SH600000"] = np.nan
    mixed = run_stock_book(close, close, volume, targets, bands, [], config)
    audit_stock_book(mixed, close, close, volume, targets, bands, [], config)
    assert mixed["trades"].shares.tolist() == [6000, 6300]

    print(json.dumps(dict(checks=10, flat_fees=fills.fee.tolist(), star_shares=star["trades"].shares.tolist(),
                          blocked_sell_retried=limit["trades"].date.tolist(),
                          suspension_retried=suspension["trades"].date.tolist(),
                          final_dividend_cash=daily.loc["2025-06-06", "cash"],
                          max_balance_error=max(max(audit["maximum_errors"].values()),
                                                max(payout_audit["maximum_errors"].values())))))


if __name__ == "__main__":
    main()

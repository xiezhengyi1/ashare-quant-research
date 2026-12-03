"""Reconcile the frozen 237-trade account without replaying trades."""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ...round2.book import prepare
from ...round2.verify_account import verify
from ...round3.stock_eval import STUDY, TEST
from ..volume.replay import score


HERE = Path(__file__).resolve().parent
START, END = "2026-01-05", "2026-11-30"
FROZEN = HERE.parent / "volume" / "books" / f"{START}_{END}" / "primary" / "0"
ACTIONS = STUDY / "data_audit/eastmoney_ex_dividends_20261130.csv"


def main():
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        for name in ("daily", "positions", "trades", "share_journal", "dividends"):
            copyfile(FROZEN / f"{name}.csv", directory / f"main_{name}.csv")
        audit = verify(directory, TEST, ACTIONS)

    daily = pd.read_csv(FROZEN / "daily.csv", parse_dates=["date"]).set_index("date")
    trades = pd.read_csv(FROZEN / "trades.csv", parse_dates=["date", "signal_date"])
    dividends = pd.read_csv(FROZEN / "dividends.csv", parse_dates=["date"])
    dated = dividends.groupby(["date", "kind"]).amount.sum().unstack()
    dated = dated.reindex(index=daily.index, columns=["accrue", "pay"]).fillna(0)
    outstanding = (dated.accrue - dated.pay).cumsum()
    np.testing.assert_allclose(outstanding, daily.receivable, atol=1e-6)
    np.testing.assert_allclose(dated.pay, daily.dividend_cash, atol=1e-6)

    market, _ = prepare(TEST, END)
    signals, eligible = score(TEST, market, END)
    assert daily.index.equals(market["open_raw"].loc[START:END].index)
    assert audit["days"] == 219 and audit["trades"] == 237
    for trade in trades.itertuples():
        assert market["volume"].at[trade.signal_date, trade.code] > 0
        assert market["close_raw"].at[trade.signal_date, trade.code] > 0
        if trade.reason != "forced":
            assert eligible.at[trade.signal_date, trade.code]
            assert np.isfinite(signals["primary"].at[trade.signal_date, trade.code])
        assert market["volume"].at[trade.date, trade.code] > 0
        np.testing.assert_allclose(
            trade.price, market["open_raw"].at[trade.date, trade.code], atol=1e-8, rtol=0
        )
        lower = market["lower_limit"].at[trade.date, trade.code]
        upper = market["upper_limit"].at[trade.date, trade.code]
        assert lower < trade.price if trade.side == "sell" else trade.price < upper

    audit["max_abs_errors_cny"]["cash_receivable"] = float((outstanding - daily.receivable).abs().max())
    audit["source"] = str(FROZEN.relative_to(HERE.parent))
    audit["net_return"] = float(daily.nav.iloc[-1] / daily.nav.iloc[0] - 1)
    audit["opening_nav_cny"] = float(daily.nav.iloc[0])
    audit["closing_nav_cny"] = float(daily.nav.iloc[-1])
    audit["signal_coverage_trades"] = len(trades)
    audit["finite_rule_score_trades"] = int(trades.reason.ne("forced").sum())
    audit["execution_open_volume_and_side_limit_trades"] = len(trades)
    audit["checks"].extend([
        "daily cash receivable and dividend payments reconstructed from event journal",
        "daily listed and pending stock valuation",
        "trade signal-day market data and non-forced rule score",
        "trade execution opening mark, positive volume and side-specific price limit",
    ])
    audit["scope_limit"] = (
        "Compared against the frozen replay's input provider and limit approximation. "
        "Dividend and tax journal completeness and external market data accuracy are outside this check."
    )
    (HERE / "reconciliation.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

import pandas as pd
import pytest

from experiments.stock_50pct_20261201.round7.divchange.run import signal_frames


def test_signal_uses_own_share_basis_and_excludes_same_day_implementation(tmp_path):
    dates = pd.date_range("2024-01-01", "2024-07-01")
    codes = ["SH600000", "SH600001"]
    prices = pd.DataFrame({"SH600000": 100.0, "SH600001": 50.0}, index=dates)
    prices.loc["2024-04-02":, "SH600000"] = 50
    calendar = prices.index
    events = tmp_path / "events.csv"
    events.write_text(
        "SECUCODE,REPORT_DATE,NOTICE_DATE,EQUITY_RECORD_DATE,EX_DIVIDEND_DATE,"
        "PRETAX_BONUS_RMB,ASSIGN_PROGRESS\n"
        "600000.SH,2023-12-31,2024-01-01,2024-01-02,2024-01-03,10,实施分配\n"
        "600000.SH,2024-03-31,2024-04-01,2024-04-01,2024-04-02,10,实施分配\n"
        "600000.SH,2024-03-31,2024-04-01,2024-04-02,2024-04-03,5,实施分配\n"
        "600001.SH,2024-03-31,2024-07-01,2024-06-29,2024-06-30,10,实施分配\n"
        "600000.SH,2024-06-30,2024-06-30,2024-06-30,2024-07-01,50,实施分配\n",
        encoding="utf-8",
    )
    scores, mask, coverage = signal_frames(
        {"eligible": pd.DataFrame(True, index=calendar, columns=codes), "close_raw": prices,
         "factor": prices / prices, "volume": prices},
        [events],
        [],
    )
    # July 1 minus 180 days is January 3 and minus 90 days is April 2.
    assert scores["primary"].loc["2024-07-01", "SH600000"] == pytest.approx(.01)
    assert scores["control"].loc["2024-07-01", "SH600000"] == pytest.approx(.03)
    assert not mask.loc["2024-07-01", "SH600001"]
    assert coverage.loc["2024-07-01"].tolist() == [1, 1]

"""Deterministic, synthetic-only checks of the round-two share ledger."""

import numpy as np
import pandas as pd

from quantlab.core.fund_dividends import CashDistribution
from experiments.stock_50pct_20261201.execution_audit.strict_share_portfolio import run_share_portfolio as original_book
from experiments.stock_50pct_20261201.round2.share_book import ShareDistribution, distribution_shares, run_share_portfolio


def inputs(sessions=9):
    dates = pd.bdate_range("2020-06-01", periods=sessions)
    codes = [f"SH600{i:03d}" for i in range(12)]
    price = pd.DataFrame(10., index=dates, columns=codes)
    score = price.copy()
    score.iloc[:, :] = np.tile(np.arange(12, 0, -1), (len(dates), 1))
    pred = score.rename_axis(index="datetime", columns="instrument").stack().rename("score").to_frame()
    pred["fold"] = 0
    return dict(predictions=pred, open_raw=price.copy(), close_raw=price.copy(), volume=price*100000,
                factor=price/10, eligible=price.astype(bool), upper_limit=price*2, lower_limit=price/2,
                dividends=[], model="score", fold=0)


def test_existing_cash_ledger_exact_match():
    data = inputs(22)
    dates = data["open_raw"].index
    code = "SH600001"
    dividend = CashDistribution(code, str(dates[2].date()), str(dates[3].date()), str(dates[6].date()), .5)
    data["dividends"] = [dividend]
    for field in ["open_raw", "close_raw"]:
        data[field].loc[dates[3]:, code] = 9.5
    data["factor"].loc[dates[3]:, code] = 10/9.5
    data["eligible"].loc[dates[3]:dates[4], code] = False
    data["volume"].loc[dates[4], code] = 0.
    for phase in range(5):
        old, new = original_book(**data, phase=phase), run_share_portfolio(**data, phase=phase)
        for key in ["positions", "trades", "dividends", "tax_journal", "unresolved_actions"]:
            pd.testing.assert_frame_equal(new[key], old[key], check_exact=True)
        pd.testing.assert_frame_equal(new["daily"][old["daily"].columns], old["daily"], check_exact=True)
        assert {k: new["metrics"][k] for k in old["metrics"]} == old["metrics"]


def test_cash_and_shares_with_original_shares_sold_on_ex_date():
    data = inputs()
    dates = data["open_raw"].index
    record, ex, listed, paid = (str(d.date()) for d in dates[2:6])
    code = "SH600000"
    data["dividends"] = [CashDistribution(code, record, ex, paid, .5)]
    event = ShareDistribution(code, record, ex, 2., .5)
    for field in ["open_raw", "close_raw"]:
        data[field].loc[ex:, code] = 7.6
    data["factor"].loc[ex:, code] = 10/7.6
    data["eligible"].loc[record:, code] = False
    result = run_share_portfolio(**data, share_distributions=[event])
    journal = result["share_journal"].set_index("kind")
    held = int(result["positions"].loc[record, code])
    bonus, transfer = distribution_shares(event, held)
    extra = bonus + transfer
    daily = result["daily"]
    assert journal.date.to_dict() == {"record": record, "accrue": ex, "list": listed}
    assert journal.loc["accrue", "shares"] == extra
    assert daily.at[ex, "stock_receivable"] == extra * 7.6
    assert daily.at[ex, "receivable"] == held * .5
    assert daily.at[listed, "stock_receivable"] == 0
    assert daily.at[paid, "dividend_cash"] == held * .5
    assert result["positions"].loc[ex, code] == 0
    sells = result["trades"].query("code == @code and side == 'sell'").set_index("date")
    assert sells.shares.to_dict() == {ex: held, listed: extra}
    assert sells.commission.to_list() == [5., 5.]
    assert np.isclose(daily.at[ex, "tax_paid"], .2 * bonus)
    assert np.isclose(daily.at[paid, "tax_paid"], .2 * held * .5)
    assert np.isclose(daily.tax_paid.sum(), .2 * (bonus + held * .5))
    assert np.isclose(daily.at[record, "nav"] - daily.at[ex, "nav"],
                      sells.at[ex, "fee"] + .2 * (bonus + held * .5))
    assert result["metrics"]["unresolved_held_actions"] == 0


def test_unlisted_period_end_and_halted_ex_date():
    data = inputs(4)
    dates = data["open_raw"].index
    code = "SH600000"
    record, ex = str(dates[-2].date()), str(dates[-1].date())
    data["volume"].loc[ex, code] = 0.
    data["factor"].loc[ex, code] = 1.25
    event = ShareDistribution(code, record, ex, 0., 2.5)
    result = run_share_portfolio(**data, share_distributions=[event])
    held = int(result["positions"].loc[record, code])
    assert result["share_journal"].kind.tolist() == ["record", "accrue"]
    assert result["positions"].loc[ex, code] == held
    assert result["daily"].at[ex, "stock_receivable"] == held*.25*8.
    assert result["daily"].at[record, "nav"] == result["daily"].at[ex, "nav"]
    assert distribution_shares(ShareDistribution(code, record, ex, .5, .5), 333) == (16, 17)

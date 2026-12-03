"""Archive the BaoStock presample and extract the two entry bars."""

from pathlib import Path

import baostock as bs
import pandas as pd

from ...round14.peer.fetch_baostock import MIN_FIELDS, fetch


HERE = Path(__file__).resolve().parent
FIRST, LAST = "2026-01-05", "2026-08-18"
CODE = "sz.300308"


def main():
    login = bs.login()
    assert login.error_code == "0", login.error_msg
    calendar_fields, calendar_rows = fetch(bs.query_trade_dates(FIRST, LAST))
    fields, rows = fetch(bs.query_history_k_data_plus(
        CODE, MIN_FIELDS, start_date=FIRST, end_date=LAST, frequency="5", adjustflag="3"
    ))
    bs.logout()

    calendar = pd.DataFrame(calendar_rows, columns=calendar_fields)
    dates = pd.Index(calendar.loc[calendar.is_trading_day.eq("1"), "calendar_date"], name="date")
    raw = pd.DataFrame(rows, columns=fields)
    assert raw.code.eq(CODE).all() and raw.adjustflag.eq("3").all()
    assert not raw.duplicated(["date", "time"]).any()
    counts = raw.groupby("date", sort=False).size()
    assert counts.eq(48).all()
    pd.testing.assert_index_equal(counts.index, dates)
    clock = raw.time.str.slice(8, 12)
    confirm = raw.loc[clock.eq("1000")].set_index("date").close.rename("confirm")
    fill = raw.loc[clock.eq("1010")].set_index("date")[["open", "volume"]].rename(columns={"open": "fill"})
    pd.testing.assert_index_equal(confirm.index, dates)
    pd.testing.assert_index_equal(fill.index, dates)
    minutes = confirm.to_frame().join(fill, validate="one_to_one")
    assert minutes.apply(pd.to_numeric).gt(0).all().all()

    raw.to_csv(HERE / "minute_baostock_sz.300308.csv", index=False)
    calendar.to_csv(HERE / "calendar_baostock.csv", index=False)
    minutes.to_csv(HERE / "minutes.csv")
    print(f"{len(minutes)} dates, {len(raw)} unadjusted five-minute bars")


if __name__ == "__main__":
    main()

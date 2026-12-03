"""Reconcile the frozen news experiment's validation-only source records."""

import json

import pandas as pd

from .stability_news_v22 import OUT, read_lock


def reconcile():
    read_lock()
    directory = OUT / "raw_validation"
    closes = OUT / "validation_us_close.csv"
    calendar = OUT / "validation_release_calendar.csv"
    original_prices = pd.concat([pd.read_csv(directory/f"{name}.csv", index_col=0, parse_dates=True)
                                 for name in ("SP500", "VIXCLS")], axis=1, join="inner").dropna()
    origin_calendar = directory / "calendar_as_collected.csv"
    if not origin_calendar.exists():
        origin_calendar.write_bytes(calendar.read_bytes())
    events = pd.read_csv(origin_calendar, dtype=str)
    payload = json.loads((directory / "ifind_index_tail.json").read_text(encoding="utf-8"))["data"]["answer"]
    names = {"VIX.GI": "VIXCLS", "SPX.GI": "SP500"}
    checks = []
    for line in payload.splitlines()[2:]:
        code, _, day, close = line.strip("|").split("|")
        checks.append(dict(observation_date=pd.to_datetime(day, format="%Y%m%d"),
                           name=names[code], level=float(close)))
    comparison = pd.DataFrame(checks).pivot(index="observation_date", columns="name", values="level")
    check_date = pd.Timestamp("2026-11-25")
    supplement = pd.Timestamp("2026-11-27")
    assert original_prices.index[-1] == check_date and original_prices.loc[check_date].equals(comparison.loc[check_date])
    assert comparison.loc[supplement].to_dict() == {"SP500": 7297.49, "VIXCLS": 23.81}
    final = pd.concat([original_prices, comparison.loc[[supplement]]])
    used = events.us_date.isin(final.index.strftime("%Y-%m-%d"))
    unmatched = events.loc[~used]
    assert unmatched[["kind", "us_date"]].values.tolist() == [["payroll", "2026-04-03"]]
    unmatched.to_csv(directory/"release_without_us_close.csv", index=False)
    events.loc[used].to_csv(calendar, index=False)
    final.to_csv(closes)
    print(f"{len(final)} joint closes, {used.sum()} events and {len(unmatched)} non-session releases archived")


if __name__ == "__main__":
    reconcile()

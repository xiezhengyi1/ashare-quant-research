"""Build and audit the intraday training inputs from the three BaoStock exports."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODES = ("000063", "000725", "002281")
YEARS = ("2024", "2025")
FIRST_TRAIN = "2024-01-01"
MORNING = ("0935", "0940", "0945", "0950", "0955", "1000")
FIELDS = ("code", "date", "open30", "high30", "low30", "confirm", "volume30", "fill", "minute_volume")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def minute_marks(start, stop):
    return {f"{minute // 60:02d}{minute % 60:02d}" for minute in range(start, stop + 1, 5)}


def main():
    calendar = read_rows(HERE / "calendar.csv")
    sessions = {row["calendar_date"] for row in calendar if row["is_trading_day"] == "1"}
    daily_rows = read_rows(HERE / "daily.csv")
    daily = {(row["code"], row["date"]): row for row in daily_rows}
    assert len(daily_rows) == len(daily)
    assert set(daily) == {(code, date) for code in CODES for date in sessions}
    dividends = read_rows(HERE / "dividends.csv")
    cash_dividends = {(row["code"].split(".")[1], row["dividOperateDate"]):
                      Decimal(row["dividCashPsBeforeTax"]) for row in dividends}
    previous = {}
    price_reference_changes = []
    suspensions = []
    for (code, date), row in sorted(daily.items()):
        assert row["adjustflag"] == "3", row
        assert row["tradestatus"] in {"0", "1"}, row
        if row["tradestatus"] == "0":
            suspensions.append((code, date))
            continue
        close = Decimal(row["close"])
        ref = Decimal(row["prev_close"])
        assert abs((close / ref - 1) * 100 - Decimal(row["pctChg"])) <= Decimal("0.0001"), row
        if code in previous and ref != previous[code]:
            dividend = cash_dividends[code, date]
            assert ref == (previous[code] - dividend).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), row
            price_reference_changes.append({
                "code": code, "date": date, "previous_traded_close": str(previous[code]),
                "prev_close": str(ref), "cash_dividend_per_share_before_tax": str(dividend),
            })
        previous[code] = close
    assert {(record["code"], record["date"]) for record in price_reference_changes} == set(cash_dividends)

    minutes = defaultdict(dict)
    sources = [HERE / path for path in ("calendar.csv", "daily.csv", "dividends.csv", "securities.csv")]
    raw_counts = {}
    expected_times = minute_marks(9 * 60 + 35, 11 * 60 + 30) | minute_marks(13 * 60 + 5, 15 * 60)
    for code in CODES:
        for year in YEARS:
            source = HERE / f"minute_baostock_sz.{code}_{year}.csv"
            sources.append(source)
            rows = read_rows(source)
            raw_counts[source.name] = len(rows)
            for row in rows:
                date = row["date"]
                clock = row["time"][8:12]
                assert row["code"] == f"sz.{code}" and date[:4] == year and row["adjustflag"] == "3", row
                assert row["time"] == date.replace("-", "") + clock + "00000", row
                assert clock not in minutes[code, date], row
                minutes[code, date][clock] = row
    traded_train = {key for key, row in daily.items() if key[1] >= FIRST_TRAIN and row["tradestatus"] == "1"}
    assert set(minutes) == traded_train, (traded_train - set(minutes), set(minutes) - traded_train)
    records = []
    open_close_disagreements = []
    all_session_volume_disagreements = 0
    for (code, date), bars in sorted(minutes.items()):
        assert set(bars) == expected_times, (code, date, expected_times - set(bars), set(bars) - expected_times)
        row = daily[code, date]
        opening = bars[MORNING[0]]["open"]
        high = max((bars[clock]["high"] for clock in MORNING), key=Decimal)
        low = min((bars[clock]["low"] for clock in MORNING), key=Decimal)
        confirm = bars["1000"]["close"]
        fill = bars["1010"]["open"]
        volume = sum(int(bars[clock]["volume"]) for clock in MORNING)
        fill_volume = int(bars["1010"]["volume"])
        assert Decimal(row["low"]) <= Decimal(low) <= Decimal(confirm) <= Decimal(high) <= Decimal(row["high"]), row
        assert Decimal(row["low"]) <= Decimal(fill) <= Decimal(row["high"]), row
        assert volume > 0 and fill_volume > 0 and volume + fill_volume <= int(row["volume"]), row
        minute_close = bars["1500"]["close"]
        if Decimal(opening) != Decimal(row["open"]) or Decimal(minute_close) != Decimal(row["close"]):
            open_close_disagreements.append({
                "code": code, "date": date, "minute_open": opening, "daily_open": row["open"],
                "minute_close": minute_close, "daily_close": row["close"],
            })
        all_session_volume_disagreements += sum(int(bar["volume"]) for bar in bars.values()) != int(row["volume"])
        records.append((code, date, opening, high, low, confirm, volume, fill, fill_volume))
    output = HERE / "minutes.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(records)
    counts = Counter(f"{row[0]}_{row[1][:4]}" for row in records)
    metadata = {
        "source": "BaoStock 00.9.40",
        "raw_minute_rows": raw_counts,
        "normalized_rows_by_security_year": dict(counts),
        "daily_rows": len(daily_rows),
        "warmup_sessions": sum(date < FIRST_TRAIN for date in sessions),
        "reported_suspensions": suspensions,
        "price_reference_changes": price_reference_changes,
        "open_close_disagreements": open_close_disagreements,
        "all_session_volume_disagreements": all_session_volume_disagreements,
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in [*sources, output]},
    }
    (HERE / "audit.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


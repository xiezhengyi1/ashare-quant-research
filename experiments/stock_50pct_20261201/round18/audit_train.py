"""Audit the ten-stock training panel and write its input fingerprint."""
import csv
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

TRAIN = Path(__file__).resolve().parent / "data" / "train"
CODES = ("000001", "000333", "000651", "000858", "000895",
         "002415", "002475", "002594", "000338", "000157")
FIRST, LAST = "2023-11-01", "2025-12-31"
MINUTE_FIRST = "2024-01-01"
CENT = Decimal("0.01")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    calendar = [r["calendar_date"] for r in rows(TRAIN / "source" / "calendar.csv") if r["is_trading_day"] == "1"]
    assert calendar[0] == FIRST and calendar[-1] == LAST
    assert sum(date >= MINUTE_FIRST for date in calendar) == 485
    assert len(calendar) == 528
    limits = rows(TRAIN / "source" / "ifind_limit_checks.csv")
    reference_cash = {(r["code"], r["date"]): Decimal(r["reference_cash_per_share"])
                      for r in rows(TRAIN / "source" / "adjusted_cash_reference.csv")}
    result = {}
    for code in CODES:
        panel = rows(TRAIN / f"{code}.csv")
        daily = rows(TRAIN / "source" / f"{code}_daily.csv")
        actions = rows(TRAIN / "source" / f"{code}_dividends.csv")
        action_by_date = {r["dividOperateDate"]: r for r in actions}
        assert len(actions) == len(action_by_date)
        assert [r["date"] for r in panel] == calendar == [r["date"] for r in daily]
        panel_by_date = {r["date"]: r for r in panel}
        check_rows = [r for r in limits if r["code"] == code]
        assert len({r["date"] for r in check_rows}) == len(check_rows) >= 2
        for reference in check_rows:
            row = panel_by_date[reference["date"]]
            for field in ("limit_up", "limit_down"):
                assert Decimal(row[field]) == Decimal(reference[field]), (code, reference, row)
        previous = None
        references = []
        pauses = []
        st_dates = []
        for row, original in zip(panel, daily, strict=True):
            date = row["date"]
            assert original["code"] == f"sz.{code}" and original["adjustflag"] == "3"
            assert row["tradable"] == original["tradestatus"]
            if original["isST"] == "1":
                st_dates.append(date)
            if row["tradable"] == "0":
                pauses.append(date)
            if date < MINUTE_FIRST or row["tradable"] == "0":
                assert all(row[key] == "" for key in ("confirm", "fill", "volume"))
            else:
                prices = [Decimal(row[key]) for key in ("confirm", "fill")]
                assert int(original["volume"]) >= int(row["volume"]) > 0
                assert all(Decimal(row["low"]) <= price <= Decimal(row["high"]) for price in prices)
            cash = Decimal(row["cash_dividend_per_share"])
            multiplier = Decimal(row["share_multiplier"])
            event = action_by_date.get(date)
            if event:
                assert cash == Decimal(event["dividCashPsBeforeTax"] or "0")
                assert multiplier == 1 + Decimal(event["dividStocksPs"] or "0") + Decimal(event["dividReserveToStockPs"] or "0")
                assert cash == 0 or event["dividPayDate"] == date
                assert multiplier == 1 or event["dividStockMarketDate"] == date
            else:
                assert cash == 0 and multiplier == 1
            ref = Decimal(row["prev_close"])
            assert ref == Decimal(original["preclose"])
            if previous is not None:
                cash_for_reference = reference_cash.get((code, date), cash)
                expected = ((previous - cash_for_reference) / multiplier).quantize(CENT, rounding=ROUND_HALF_UP)
                assert ref == expected, (code, date, str(ref), str(expected))
                if ref != previous:
                    references.append(date)
            previous = Decimal(row["close"])
        result[code] = {
            "daily_rows": len(panel), "minute_pairs": sum(bool(r["confirm"]) for r in panel),
            "suspensions": pauses, "st_dates": st_dates, "reference_changes": references,
            "gross_cash_events": sum(Decimal(r["cash_dividend_per_share"]) > 0 for r in panel),
            "share_events": [{field: r[field] for field in (
                "dividOperateDate", "dividStocksPs", "dividReserveToStockPs", "dividStockMarketDate",
            )} for r in actions if Decimal(r["dividStocksPs"] or "0") or Decimal(r["dividReserveToStockPs"] or "0")],
            "explicit_ifind_limit_checks": len(check_rows),
        }
    fingerprints = {p.relative_to(TRAIN).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(TRAIN.rglob("*.csv"))}
    report = {"first": FIRST, "last": LAST, "minute_first": MINUTE_FIRST, "codes": result, "sha256": fingerprints}
    (TRAIN / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(calendar)} daily sessions, {sum(v['minute_pairs'] for v in result.values())} minute pairs")


if __name__ == "__main__":
    main()



import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


HERE = Path(__file__).resolve().parent
HOLDOUT = HERE.parent
CENT = Decimal("0.01")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


positions = {row["date"]: row for row in read_rows(HOLDOUT / "phase0_positions.csv")}
daily = read_rows(HOLDOUT / "phase0_daily.csv")
trades = read_rows(HOLDOUT / "phase0_trades.csv")
expected_cash = defaultdict(Decimal)
receivable_changes = defaultdict(Decimal)
expected_ledger = {}
trade_cash = defaultdict(Decimal)

for trade in trades:
    trade_cash[trade["date"]] += Decimal(trade["cash_change"])

for event in read_rows(HERE / "events.csv"):
    code = event["code"]
    record_day = event["record_date"]
    ex_day = event["ex_date"]
    payment_day = event["payment_date"]
    shares = int(positions[record_day][code])
    per_share = Decimal(event["per_10_shares"]) / 10
    entitlement = (shares * per_share).quantize(CENT)
    expected_ledger[record_day, code, "record"] = entitlement
    expected_ledger[ex_day, code, "accrue"] = entitlement
    expected_ledger[payment_day, code, "pay"] = entitlement
    expected_cash[payment_day] += entitlement
    receivable_changes[ex_day] += entitlement
    receivable_changes[payment_day] -= entitlement
    print(code, record_day, ex_day, payment_day, shares, per_share, entitlement)

ledger = read_rows(HOLDOUT / "phase0_dividends.csv")
booked = {
    (row["date"], row["code"], row["kind"]): Decimal(row["amount"]).quantize(CENT)
    for row in ledger
}
assert len(ledger) == len(booked)
assert booked == expected_ledger

receivable = Decimal(0)
previous_cash = Decimal(daily[0]["cash"])
for row in daily:
    day = row["date"]
    cash = Decimal(row["cash"])
    receivable += receivable_changes[day]
    assert Decimal(row["receivable"]).quantize(CENT) == receivable
    assert Decimal(row["dividend_cash"]).quantize(CENT) == expected_cash[day]
    assert (cash - previous_cash - trade_cash[day]).quantize(CENT) == expected_cash[day]
    previous_cash = cash

paid = sum(expected_cash.values())
booked_paid = sum(amount for (_, _, kind), amount in booked.items() if kind == "pay")
print(f"Expected {paid:.2f}, booked {booked_paid:.2f}, difference {paid - booked_paid:.2f} CNY")

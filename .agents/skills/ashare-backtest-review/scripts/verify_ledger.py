"""Independently reconstruct a daily A-share cash account (one net order per session)."""
import argparse
import csv
from collections import defaultdict
from datetime import date
from decimal import Decimal


def verify(path, initial, low_open):
    groups = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            groups[row["model"], row["code"]].append(row)
    if not groups:
        raise ValueError("Empty account file")
    count = orders = 0
    for key, rows in groups.items():
        cash, shares, previous = initial, 0, date.min
        for row in rows:
            day = date.fromisoformat(row["date"])
            qty = int(row["order"])
            shares += int(row.get("share_credit", 0))
            if day <= previous or qty < -shares:
                raise ValueError(f"{key} {day}: invalid date order or insufficient settled shares")
            if qty > 0 and (qty % 100 or (key[1].startswith("688") and qty < 200)):
                raise ValueError(f"{key} {day}: order violates project lot size")
            if low_open and qty > 0 and Decimal(row["opening"]) >= Decimal(row["prior_ref"]):
                raise ValueError(f"{key} {day}: buy on flat or higher opening")
            if qty:
                cash -= qty * Decimal(row["fill"])
                orders += 1
            cash += Decimal(row["dividend"]) - Decimal(row["tax"]) - Decimal(row["costs"])
            shares += qty
            nav = cash + shares * Decimal(row["close"])
            if (abs(cash - Decimal(row["cash"])) > Decimal(".005") or cash < 0 or
                    shares != int(row["shares"]) or abs(nav - Decimal(row["nav"])) > Decimal(".005")):
                raise ValueError(f"{key} {day}: account mismatch")
            previous = day
            count += 1
    print(f"{len(groups)} accounts, {count} valuations, {orders} fills verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ledger")
    parser.add_argument("--initial", type=Decimal, required=True)
    parser.add_argument("--low-open-entry", action="store_true")
    args = parser.parse_args()
    verify(args.ledger, args.initial, args.low_open_entry)

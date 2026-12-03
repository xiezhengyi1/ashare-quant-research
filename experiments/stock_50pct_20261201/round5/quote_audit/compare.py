import csv
import json
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HOLDOUT = ROOT.parent.parent / "round3" / "etf" / "holdout"
DATES = ("20260622", "20261125", "20261130")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quotes(sources):
    result = {}
    for source in sources:
        columns = []
        for line_no, line in enumerate(source["answer"].splitlines(), 1):
            if not line.startswith("|"):
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells[0] == "证券代码":
                columns = cells
                continue
            row = dict(zip(columns, cells))
            if row.get("交易币种") != "人民币元" or not row.get("日期"):
                continue
            for vendor_field, field in (("开盘价", "open"), ("收盘价", "close")):
                parameter = source["indicators_params"].get(vendor_field, {})
                value = row.get(vendor_field + "（单位：元）")
                if parameter.get("复权方式") == "不复权" and value:
                    key = (row["证券代码"], row["日期"], field)
                    result.setdefault(key, []).append(
                        (Decimal(value), f'{source["id"]}:{line_no}')
                    )
    return result


def compare(cache, observations):
    values = sorted({value for value, _ in observations})
    price = values[0] if len(values) == 1 else None
    difference = "" if price is None else price - Decimal(cache)
    status = (
        "MISSING" if not values else
        "VENDOR_CONFLICT" if price is None else
        "DIFFERENT" if difference else "MATCH"
    )
    return {
        "vendor_prices_cny": "|".join(map(str, values)),
        "difference_cny": difference,
        "status": status,
        "response_lines": "|".join(ref for _, ref in observations),
    }


sources = json.loads((ROOT / "ifind_responses.json").read_text(encoding="utf-8-sig"))
vendor = quotes(sources)
cached = {(row["code"], row["date"]): row for row in read(HOLDOUT / "inputs/prices.csv")}
trade_rows = []
for trade in read(HOLDOUT / "phase0_trades.csv"):
    date, code = trade["date"].replace("-", ""), trade["code"]
    source = cached[code, date]
    assert Decimal(source["open"]) == Decimal(trade["price"])
    trade_rows.append({
        "date": trade["date"],
        "code": code,
        "shares": trade["shares"],
        "execution_price_cny": trade["price"],
        "abs_trade_notional_cny": abs(Decimal(trade["shares"]) * Decimal(trade["price"])),
        "cached_open_source": source["source"],
        **compare(source["open"], vendor.get((code, date, "open"), [])),
    })
write("trade_open_audit.csv", trade_rows)

close_rows = []
for (code, date), source in cached.items():
    if date in DATES:
        close_rows.append({
            "date": date,
            "code": code,
            "cached_close_cny": source["close"],
            "cached_close_source": source["source"],
            **compare(source["close"], vendor.get((code, date, "close"), [])),
        })
write("close_audit.csv", close_rows)

for rows in (trade_rows, close_rows):
    for status in ("MATCH", "DIFFERENT", "VENDOR_CONFLICT", "MISSING"):
        selected = [row for row in rows if row["status"] == status]
        totals = sum(Decimal(row.get("abs_trade_notional_cny", "0")) for row in selected)
        print(f"{status}: {len(selected)} rows, {totals} CNY")

"""Bound the effect of repricing the frozen ETF fills without changing quantities."""
import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path


HERE = Path(__file__).resolve().parent
HOLDOUT = HERE.parent
EXPERIMENTS = HOLDOUT.parents[3]
SINA = EXPERIMENTS / "ifind_etf_200k_20261130/stability_v2_60pct/range_breakout_v5/raw_validation"
TENCENT = EXPERIMENTS / "multiasset_etf_20261010"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def ifind_ranges():
    result = {}
    for path in sorted(HERE.glob("ifind_range_responses*.json")):
        for response in json.loads(path.read_bytes()):
            params = response["indicators_params"]
            fields = ("最低价", "最高价")
            if any(params.get(field, {}).get("复权方式") != "不复权" for field in fields):
                continue
            lines = [line.strip().strip("|").split("|") for line in response["answer"].splitlines()
                     if line.strip().startswith("|")]
            for values in lines[2:]:
                row = dict(zip(lines[0], (cell.strip() for cell in values)))
                if row["证券代码"] != response["code"] or row["交易币种"] != "人民币元":
                    continue
                day = row.get("日期")
                if not day:
                    low_date, high_date = (params[field].get("交易日期") for field in fields)
                    if not low_date or low_date != high_date:
                        continue
                    day = low_date
                prices = [row[field + "（单位：元）"] for field in fields]
                if not all(prices):
                    continue
                key = (row["证券代码"], day)
                price_range = tuple(map(Decimal, prices))
                assert result.setdefault(key, price_range) == price_range, key
    return result


def main():
    trades = rows(HOLDOUT / "phase0_trades.csv")
    daily = rows(HOLDOUT / "phase0_daily.csv")
    positions = rows(HOLDOUT / "phase0_positions.csv")
    codes = sorted(set(row["code"] for row in trades))
    assert not json.loads((HOLDOUT / "inputs/splits.json").read_bytes())
    assert daily[0]["date"] == "2026-01-05" and daily[-1]["date"] == "2026-11-30"
    assert [r["date"] for r in daily] == [r["date"] for r in positions]
    quotes, tencent = {}, {}
    for code in codes:
        market = json.loads((SINA / f"sina_{code}.json").read_bytes())
        quotes[code] = {r["day"]: r for r in market["rows"]}
        number, exchange = code.split(".")
        tencent[code] = {r["date"]: r for r in rows(TENCENT / f"tencent_{exchange}{number}_raw.csv")}

    ifind = ifind_ranges()
    fills = []
    shares = Counter()
    start = Decimal(daily[0]["cash"])
    fees = Decimal(0)
    cash_flow = Decimal(0)
    improvement = Decimal(0)
    for trade in trades:
        code, day = trade["code"], trade["date"]
        raw = quotes[code][day]
        quantity = int(trade["shares"])
        opening, low, high = (Decimal(raw[f]) for f in ("open", "low", "high"))
        assert quantity and low <= opening <= high and opening == Decimal(trade["price"])
        sources = ["Sina"]
        if day in tencent[code]:
            assert (low, high) == tuple(Decimal(tencent[code][day][f]) for f in ("low", "high"))
            sources.append("Tencent")
        key = (code, day.replace("-", ""))
        if key in ifind:
            assert (low, high) == ifind[key], key
            sources.append("iFinD")
        best = low if quantity > 0 else high
        gain = quantity * (opening - best)
        fee = Decimal(5) + abs(quantity * opening) * Decimal("0.0005")
        assert abs(fee - Decimal(trade["fee"])) < Decimal("0.0000001")
        shares[code] += quantity
        fees += fee
        cash_flow -= quantity * opening
        improvement += gain
        fills.append(dict(day=day, code=code, signed_shares=quantity, opening_cny=opening,
                          low_cny=low, high_cny=high, favorable_price_cny=best, gain_cny=gain,
                          fee_cny=fee, price_range_sources="/".join(sources)))

    final = positions[-1]
    assert all(shares[code] == int(final[code]) for code in codes)
    terminal_value = sum(shares[code] * Decimal(quotes[code][final["date"]]["close"]) for code in codes)
    paid_dividends = sum(Decimal(r["amount"]).quantize(Decimal(".01"))
                         for r in rows(HOLDOUT / "phase0_dividends.csv") if r["kind"] == "pay")
    assert Decimal(daily[-1]["receivable"]) == 0
    cash = start + cash_flow - fees + paid_dividends
    nav = cash + terminal_value
    assert abs(cash - Decimal(daily[-1]["cash"])) < Decimal("0.0000001")
    assert abs(nav - Decimal(daily[-1]["nav"])) < Decimal("0.0000001")
    best_nav = nav + fees + improvement
    target = start * Decimal("1.5")
    summary = dict(trades=len(fills), start=start, actual_nav=nav, shares_value=terminal_value,
                   paid_dividends=paid_dividends, price_improvement=improvement, fees_waived=fees,
                   fee_free_nav=nav + fees, favorable_fee_free_nav=best_nav,
                   favorable_fee_free_return=best_nav/start - 1, target=target,
                   target_shortfall=target-best_nav,
                   range_double_checked=sum("/" in row["price_range_sources"] for row in fills),
                   range_by_source=dict(Counter(row["price_range_sources"] for row in fills)))
    with (HERE / "fills.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fills[0])
        writer.writeheader()
        writer.writerows(fills)
    (HERE / "summary.json").write_text(json.dumps(summary, default=str, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()

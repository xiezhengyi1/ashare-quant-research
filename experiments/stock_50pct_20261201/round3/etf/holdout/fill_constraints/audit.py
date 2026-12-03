import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HOLDOUT = HERE.parent
ROOT = HERE.parents[5]
freeze = json.loads((HOLDOUT.parents[1] / "freeze.json").read_text())
assert (freeze["selected"], freeze["phase"]) == ("etf_balanced", 0)
for name, digest in freeze["sha256"].items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name

bars = pd.read_csv(HOLDOUT / "inputs/prices.csv", dtype={"date": str})
bars["date"] = pd.to_datetime(bars.date, format="%Y%m%d").dt.strftime("%Y-%m-%d")
opens, closes, volumes, sources = [
    bars.pivot(index="date", columns="code", values=field)
    for field in ("open", "close", "volume", "source")
]
for code in opens:
    archive = pd.read_csv(ROOT / "experiments/multiasset_etf_20261010" / f"tencent_SH{code[:6]}_raw.csv", index_col="date")
    dates = sources.index[sources[code].eq("Tencent archive")]
    assert (volumes.loc[dates, code] == archive.loc[dates, "volume_lots"] * 100).all()
    assert (opens.loc[dates, code] == archive.loc[dates, "open"]).all()
    assert (closes.loc[dates, code] == archive.loc[dates, "close"]).all()

assert not json.loads((HOLDOUT / "inputs/splits.json").read_text())
ex = {(r["ex_date"], r["code"]): Decimal(str(r["per_share"]))
      for r in json.loads((HOLDOUT / "inputs/distributions.json").read_text())}
trades = pd.read_csv(HOLDOUT / "phase0_trades.csv")
daily = pd.read_csv(HOLDOUT / "phase0_daily.csv", index_col="date")
positions = pd.read_csv(HOLDOUT / "phase0_positions.csv", index_col="date")
weights = pd.Series([.165, .297, .165, .165, .198], index=positions.columns)
fills = {(r.date, r.code): r for r in trades.itertuples()}
assert len(fills) == len(trades) == 104
close_dates = list(closes.index)
monthly_first = bars.groupby(bars.date.str[:7]).date.min()
audit = []
sessions = []
for index, day in enumerate(daily.index):
    prior = close_dates[close_dates.index(day) - 1]
    execution = index % 5 == 1
    open_price = opens.loc[day].astype(float)
    available = (200000 if index == 0 else daily.loc[prior, "cash"]) + daily.loc[day, "dividend_cash"]
    shares = positions.loc[prior].copy() if index else positions.loc[day] * 0
    opening_nav = available + daily.loc[day, "receivable"] + shares @ open_price
    initial_cash = available
    sale_proceeds = 0
    buy_outlay = 0
    assert open_price.notna().all() and volumes.loc[day].gt(0).all()
    actual = trades.loc[trades.date.eq(day)]
    assert execution or actual.empty
    assert not (actual.shares.gt(0).cummax() & actual.shares.lt(0)).any()
    for buy in (False, True):
        for code, weight in weights.items():
            price = open_price[code]
            if not execution:
                continue
            reference = Decimal(str(closes.loc[prior, code])) - ex.get((day, code), Decimal(0))
            upper = (reference * Decimal("1.1")).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
            lower = (reference * Decimal(".9")).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)
            model_reference = closes.loc[prior, code] - float(ex.get((day, code), 0))
            model_upper = np.floor(model_reference * 1.1 * 1000 + .5) / 1000
            model_lower = np.floor(model_reference * .9 * 1000 + .5) / 1000
            assert float(lower) <= price <= float(upper)
            diff = weight * opening_nav / price - shares[code]
            if (diff > 0) != buy or diff == 0:
                continue
            quantity = int(abs(diff) // 100) * 100
            prior_volume = int(volumes.loc[prior, code])
            capacity = prior_volume // 100_000 * 100
            blocked = price >= float(upper) if buy else price <= float(lower)
            model_blocked = price >= model_upper - 1e-7 if buy else price <= model_lower + 1e-7
            assert model_blocked == blocked
            cap_quantity = min(quantity, capacity)
            current_value = shares @ open_price
            current_nav = available + daily.loc[day, "receivable"] + current_value
            cash_max = max(0, int((available - 5) // (100 * price * 1.0005)) * 100)
            gross_max = max(0, int((.99 * (current_nav - 5) - current_value) //
                                     (100 * price * (1 + .99 * .0005))) * 100)
            filled = (0 if blocked else min(cap_quantity, cash_max, gross_max)) if buy else (
                0 if blocked else cap_quantity
            )
            row = fills.get((day, code))
            signed = filled if buy else -filled
            assert signed == (row.shares if row else 0), (day, code, signed, row)
            cost = 5 + filled * price * .0005 if filled else 0
            change = -signed * price - cost
            if row:
                assert abs(row.fee - cost) < 1e-8 and abs(row.cash_change - change) < 1e-8
                assert row.price == price and signed % 100 == 0
            audit.append(dict(date=day, signal_day=prior, month_first=(day == monthly_first[day[:7]]),
                              code=code, side="buy" if buy else "sell", desired_shares=abs(diff),
                              lot_shares=quantity, prior_volume_shares=prior_volume,
                              prior_volume_source=sources.loc[prior, code], capacity_shares=capacity,
                              day_volume_shares=int(volumes.loc[day, code]), participation=filled/prior_volume,
                              reference=reference, ex_cash=ex.get((day, code), 0), upper=upper, lower=lower,
                              model_upper=model_upper, model_lower=model_lower,
                              open=price, price_blocked=blocked, side_limit_gap=round(float(upper)-price if buy else price-float(lower), 3),
                              side_limit_gap_ratio=(float(upper)-price if buy else price-float(lower))/float(reference),
                              pre_order_cash=available, cash_max=cash_max if buy else None,
                              gross_max=gross_max if buy else None, filled_shares=signed,
                              fee=cost, cash_change=change))
            available += change
            shares[code] += signed
            sale_proceeds += change if not buy else 0
            buy_outlay -= change if buy else 0
            assert available >= -1e-8 and shares[code] >= 0
    assert abs(available - daily.loc[day, "cash"]) < 1e-8
    assert shares.equals(positions.loc[day])
    if execution:
        sessions.append(dict(date=day, signal_day=prior, month_first=(day == monthly_first[day[:7]]),
                             opening_cash=initial_cash, sale_proceeds=sale_proceeds, buy_outlay=buy_outlay,
                             same_auction_cash_shortfall=max(0, buy_outlay-initial_cash),
                             closing_cash=available))
out = pd.DataFrame(audit)
out.to_csv(HERE / "orders.csv", index=False)
pd.DataFrame(sessions).to_csv(HERE / "sessions.csv", index=False)
print(out[out.filled_shares.ne(0)].nlargest(5, "participation").to_string(index=False))
print(out.nsmallest(5, "side_limit_gap_ratio").to_string(index=False))
print(out[out.filled_shares.abs().ne(out.lot_shares)].to_string(index=False))
print(pd.DataFrame(sessions).query("same_auction_cash_shortfall>0").to_string(index=False))

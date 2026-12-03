import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
RAW = ROOT / "experiments/ifind_etf_200k_20261130/stability_v2_60pct/range_breakout_v5/raw_validation"
bars = pd.read_csv(HERE.parent / "inputs/prices.csv", dtype={"date": str})
bars["date"] = pd.to_datetime(bars.date, format="%Y%m%d").dt.strftime("%Y-%m-%d")
bars = bars.loc[bars.date.between("2026-01-05", "2026-11-30")]
sina = []
for code in sorted(bars.code.unique()):
    data = json.loads((RAW / f"sina_{code}.json").read_text())
    sina.append(pd.DataFrame(data["rows"]).rename(columns={"day": "date"}).assign(code=code))
sina = pd.concat(sina).astype({field: float for field in ("open", "high", "low", "close", "volume")})
comp = bars.merge(sina, on=["code", "date"], how="outer", validate="one_to_one",
                  suffixes=("_frozen", "_sina"), indicator=True)
assert len(comp) == 1095 and comp["_merge"].eq("both").all()
for col in ("open", "close", "volume"):
    comp[f"{col}_difference"] = comp[f"{col}_sina"] - comp[f"{col}_frozen"]
comp["volume_relative_difference"] = comp.volume_difference / comp.volume_frozen
comp.to_csv(HERE / "daily_source_comparison.csv", index=False)

orders = pd.read_csv(HERE / "orders.csv")
prior_source = sina[["date", "code", "volume"]].rename(
    columns={"date": "signal_day", "volume": "sina_prior_volume"})
orders = orders.merge(prior_source, on=["signal_day", "code"], validate="many_to_one")
orders["sina_participation"] = orders.filled_shares.abs() / orders.sina_prior_volume
orders["sina_capacity_shares"] = orders.sina_prior_volume // 100_000 * 100
orders["sina_volume_would_clip"] = orders.sina_capacity_shares < orders.lot_shares
assert orders.open.eq(orders.merge(sina, on=["date", "code"], suffixes=("", "_sina")).open_sina).all()
orders.to_csv(HERE / "orders.csv", index=False)
print(comp.groupby("source")[["open_difference","close_difference","volume_difference"]].agg(
    lambda diff: diff.ne(0).sum()))
print(comp.groupby("source").volume_relative_difference.agg(lambda diff: diff.abs().max()))
print("Sina capacity clips:", orders.sina_volume_would_clip.sum())
print(orders.nlargest(1, "sina_participation").to_string(index=False))


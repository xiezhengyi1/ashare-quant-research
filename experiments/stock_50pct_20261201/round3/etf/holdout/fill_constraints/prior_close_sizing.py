from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HOLDOUT = HERE.parent
orders = pd.read_csv(HERE / "orders.csv")
daily = pd.read_csv(HOLDOUT / "phase0_daily.csv")
positions = pd.read_csv(HOLDOUT / "phase0_positions.csv")
holdings = positions.melt(id_vars="date", var_name="code", value_name="prior_shares")
bars = pd.read_csv(HOLDOUT / "inputs/prices.csv", dtype={"date": str})
bars["date"] = pd.to_datetime(bars.date, format="%Y%m%d").dt.strftime("%Y-%m-%d")
weights = dict(zip(positions.columns[1:], [.165, .297, .165, .165, .198]))
prior = holdings.merge(bars[["date", "code", "close"]], on=["date", "code"], validate="one_to_one")
prior = prior.merge(daily[["date", "nav"]], on="date", validate="many_to_one")
prior = prior.rename(columns={"date": "signal_day", "close": "prior_close", "nav": "prior_close_nav"})
audit = orders.merge(prior, on=["signal_day", "code"], validate="many_to_one")
assert len(audit) == 220
audit["prior_close_raw_target"] = audit.code.map(weights) * audit.prior_close_nav / audit.prior_close - audit.prior_shares
audit["prior_close_lot_target"] = (np.trunc(audit.prior_close_raw_target / 100) * 100).astype(int)
audit["open_lot_target"] = audit.lot_shares * audit.side.map({"buy": 1, "sell": -1})
audit["open_raw_target"] = audit.desired_shares * audit.side.map({"buy": 1, "sell": -1})
audit["difference_shares"] = audit.prior_close_lot_target - audit.open_lot_target
audit["raw_direction_flip"] = (audit.prior_close_raw_target * audit.open_raw_target).lt(0)
audit["lot_direction_flip"] = (audit.prior_close_lot_target * audit.open_lot_target).lt(0)
audit["open_nonzero_to_prior_close_zero"] = audit.open_lot_target.ne(0) & audit.prior_close_lot_target.eq(0)
audit["open_zero_to_prior_close_nonzero"] = audit.open_lot_target.eq(0) & audit.prior_close_lot_target.ne(0)
audit["original_fill_to_prior_close_zero"] = audit.filled_shares.ne(0) & audit.prior_close_lot_target.eq(0)
columns = ["date", "signal_day", "code", "prior_shares", "prior_close", "prior_close_nav", "open",
           "prior_close_raw_target", "open_raw_target", "prior_close_lot_target", "open_lot_target",
           "difference_shares", "filled_shares", "raw_direction_flip", "lot_direction_flip",
           "open_nonzero_to_prior_close_zero", "open_zero_to_prior_close_nonzero",
           "original_fill_to_prior_close_zero"]
audit[columns].to_csv(HERE / "prior_close_sizing.csv", index=False)
print("different targets", audit.difference_shares.ne(0).sum())
print("sessions with different targets", audit.loc[audit.difference_shares.ne(0), "date"].nunique())
print("different targets on original fills", (audit.difference_shares.ne(0) & audit.filled_shares.ne(0)).sum())
print(audit[columns[13:]].sum().to_string())
print(audit.loc[audit.difference_shares.abs().idxmax(), columns[:13]].to_string())
print(audit.loc[audit.original_fill_to_prior_close_zero, ["date", "code", "filled_shares"]].to_string(index=False))


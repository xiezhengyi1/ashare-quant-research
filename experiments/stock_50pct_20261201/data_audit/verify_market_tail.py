"""Check published Qlib execution units against market-wide raw daily-bar snapshots."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from quantlab.core.io import Panel

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", type=Path)
    args = parser.parse_args()
    panel = Panel(args.provider)
    codes = panel.codes("csi800_pit")
    first, last = pd.Timestamp("2026-09-29"), panel.calendar.max()
    values = {key:panel.load(key,codes=codes,start=first,end=last,use_cache=False)
              for key in ("open","high","low","close","factor","volume","amount")}
    membership = panel.instruments("csi800_pit").mask(values["open"].index,codes)
    stats = []
    for i, day in enumerate(values["open"].index):
        raw = json.loads((HERE / f"marketwide_eod_tail/{day.date()}.json").read_text(encoding="utf8"))
        frame = pd.DataFrame(raw["rows"],columns=raw["fields"]).set_index("symbol").reindex(codes)
        factor = values["factor"].iloc[i].astype("float64")
        mask = membership.iloc[i] & (frame.volume>0) & (values["volume"].iloc[i]>0)
        errors = [((values[col].iloc[i].astype("float64") / factor).round(2)-frame[col]).abs()
                  for col in ("open","high","low","close")]
        price_error = pd.concat(errors, axis=1).max(axis=1)
        vol_ratio = values["volume"].iloc[i]*factor/frame.volume
        amt_ratio = values["amount"].iloc[i]/frame.amount
        stats.append({"date":str(day.date()),"members":membership.iloc[i].sum(),"matched":mask.sum(),
                      "max_raw_price_error_yuan":price_error[mask].max(),
                      "stock_days_over_one_cent":int((price_error[mask]>.010001).sum()),
                      "median_volume_ratio":vol_ratio[mask].median(),"median_amount_ratio":amt_ratio[mask].median()})
    dest = HERE / f"market_overlap_to_{last.date()}.csv"
    pd.DataFrame(stats).to_csv(dest,index=False)
    print(pd.DataFrame(stats).agg({"matched":"sum","max_raw_price_error_yuan":"max","stock_days_over_one_cent":"sum",
                                  "median_volume_ratio":"median","median_amount_ratio":"median"}))


if __name__ == "__main__":
    main()

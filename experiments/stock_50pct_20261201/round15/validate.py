"""Paired replay of the original and the time-selected entry clock."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..round12.replay import bars
from .engine import minutes, simulate


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def panel(code, exchange):
    filename = f"intraday_baostock_{exchange}.{code}.csv"
    raw = pd.read_csv(PROJECT/"round12"/filename)
    frame = bars(code, minutes(raw))
    assert len(frame) == 69 and frame.perp_return.notna().all()
    spot = pd.read_csv(PROJECT/"round13/spot_20261202.csv", dtype={"code":str}, parse_dates=["date"])
    next_bar = pd.read_csv(ROOT/"day_20261202.csv", dtype={"code":str}, parse_dates=["date"])
    extra = spot.merge(next_bar, on=["code","date"], validate="one_to_one", suffixes=("","_minute"))
    extra = extra.loc[extra.code == code].set_index("date")
    assert len(extra) == 1 and extra.open.iloc[0] >= extra.prev_close.iloc[0]
    index = (frame.close/frame.prev_close).cumprod()
    extra["ma5"] = index.tail(5).mean()
    extra["ma20"] = index.tail(20).mean()
    extra["tradable"] = 1
    return pd.concat([frame,extra])


def main():
    lock = json.loads((ROOT/"train/lock.json").read_bytes())
    for name, digest in lock["sha256"].items():
        assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest() == digest, name
    challenger, selected = lock["challenger"], lock["selected"]
    books = []
    for code, exchange in (("300308","sz"), ("688825","sh")):
        frame = panel(code, exchange)
        for alert, market in [(False,"all"),(True,"overseas")]:
            for role, rule, slip in [("prior","early",.0005), ("challenger",challenger,.0005),
                                     ("selected",selected,.0005), ("stress",selected,.001)]:
                rows = simulate(code, frame, rule, alert=alert, slip=slip)
                rows["model"] = f"{market}_{role}"
                rows["rule"] = rule
                books.append(rows)
    ledger = pd.concat(books)
    baseline = pd.read_csv(PROJECT/"round14/accounts.csv",dtype={"code":str},parse_dates=["date"])
    baseline = baseline[baseline.model.str.endswith("_prior")].copy()
    baseline.model = baseline.model.map({"all_low_prior":"all_prior","alert_low_prior":"overseas_prior"})
    cmp = baseline.merge(ledger,on=["date","model","code"],validate="one_to_one")
    assert len(cmp)==len(baseline) and np.allclose(cmp.nav_x,cmp.nav_y,atol=1e-7,rtol=0)
    ledger.to_csv(ROOT/"accounts.csv",index=False)
    fills = ledger.loc[ledger.order.ne(0)]
    fills.to_csv(ROOT/"fills.csv",index=False)
    scores=[]
    for model, group in ledger.groupby("model"):
        nav = group.groupby("date").nav.sum()
        buys = group.order.gt(0)
        scores.append(dict(model=model, rule=group.rule.iloc[0], final=nav.iloc[-1], net=nav.iloc[-1]/200000-1,
                           maxdd=(nav/nav.cummax().clip(lower=200000)-1).min(), days=len(nav),
                           buys=int(buys.sum()), later_buys=int((buys & group.clock.eq("10:35")).sum()),
                           sells=int(group.order.lt(0).sum()), costs=group.costs.sum(), tax=group.tax.sum()))
    summary = pd.DataFrame(scores)
    summary.to_csv(ROOT/"validation.csv",index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

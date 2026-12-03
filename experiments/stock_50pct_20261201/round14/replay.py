"""Apply the frozen 2025 selection to the original two 2026 accounts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..round12.replay import PAIRS, bars
from ..round13.validate import account
from .model import accept_entry


ROOT = Path(__file__).resolve().parent
R12 = ROOT.parent / "round12"


def morning(code, venue):
    path = R12 / f"intraday_baostock_{venue}.{code}.csv"
    raw = pd.read_csv(path, parse_dates=["date"], dtype={"time":str})
    time = raw.time.str.slice(8, 12)
    first = raw[time.between("0935", "1000")].groupby("date")
    assert first.size().eq(6).all()
    observed = first.agg(high30=("high","max"), low30=("low","min"), confirm=("close","last"))
    fills = raw.loc[time.eq("1010")].set_index("date")[["open","volume"]].rename(columns={"open":"fill"})
    return observed.join(fills, validate="one_to_one")


def main():
    lock = json.loads((ROOT/"train/lock.json").read_bytes())
    assert lock["scope"] == "registered_four_stock_panel" and lock["input_date_range"][-1] <= "2025-12-31"
    for path, digest in lock["sha256"].items():
        assert hashlib.sha256((ROOT.parent/path).read_bytes()).hexdigest() == digest, path
    all_books, decisions = [], []
    for code, venue in (("300308","sz"), ("688825","sh")):
        data = bars(code, morning(code, venue))
        eligible = data.loc[(data.open < data.prev_close) & (data.ma5 > data.ma20) & (data.confirm > data.open)]
        allowed = []
        for day, b in eligible.iterrows():
            yes = bool(accept_entry(b.open, b.prev_close, b.confirm, b.high30, b.low30, lock))
            if yes:
                allowed.append(day)
            decisions.append(dict(date=day, code=code, gap_down=b.open/b.prev_close-1,
                                  confirm=b.confirm, fill=b.fill, limit_price=b.prev_close,
                                  limit_met=b.fill<b.prev_close, overseas_low=b.perp_return<0, accepted=yes))
        for entry in ("all_low", "alert_low"):
            for label, entry_days, slip in [("prior",None,.0005),("locked",set(allowed),.0005),
                                            ("stress",set(allowed),.001)]:
                book = pd.DataFrame(account(code, data, entry, "invalidation", slip, entry_days))
                book["model"] = f"{entry}_{label}"
                all_books.append(book)
    journal = pd.concat(all_books)
    reference = pd.read_csv(ROOT.parent/"round13/accounts.csv", dtype={"code":str}, parse_dates=["date"])
    reference = reference[reference.model.str.endswith("_selected")].copy()
    reference["model"] = reference.model.str.replace("_selected","_prior",regex=False)
    comp = reference.merge(journal, on=["date","code","model"], validate="one_to_one")
    assert len(comp) == len(reference) and np.allclose(comp.nav_x, comp.nav_y, rtol=0, atol=1e-7)
    pd.DataFrame(decisions).to_csv(ROOT/"decisions.csv", index=False)
    journal.to_csv(ROOT/"accounts.csv", index=False)
    summary = []
    for name, group in journal.groupby("model"):
        nav = group.groupby("date").nav.sum()
        summary.append(dict(model=name, terminal=nav.iloc[-1], net=nav.iloc[-1]/200000-1,
                            max_drawdown=(nav/nav.cummax().clip(lower=200000)-1).min(),
                            buys=int((group.order>0).sum()), sells=int((group.order<0).sum()),
                            fees=group.costs.sum(), tax=group.tax.sum()))
    day = pd.read_csv(ROOT.parent/"round13/spot_20261202.csv")
    assert day.open.ge(day.prev_close).all()
    last = journal.sort_values("date").groupby(["model","code"]).tail(1)
    assert last.shares.eq(0).all() and len(day) == len(PAIRS)
    result = pd.DataFrame(summary)
    result.to_csv(ROOT/"validation.csv", index=False)
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    main()

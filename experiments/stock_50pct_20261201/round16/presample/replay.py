"""Fixed-exit, single-stock diagnostic ahead of the joint overseas-contract window."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from ...round15.train.train import metrics
from ..audit import audit_book
from ..engine import simulate


HERE = Path(__file__).resolve().parent


def main():
    lock = json.loads((HERE.parent/"train/lock.json").read_bytes())
    for source, digest in lock["sha256"].items():
        assert hashlib.sha256((HERE.parent.parent/source).read_bytes()).hexdigest() == digest
    day = pd.read_csv(HERE/"daily.csv",parse_dates=["date"]).set_index("date").sort_index()
    minute = pd.read_csv(HERE/"minutes.csv",parse_dates=["date"]).set_index("date").sort_index()
    idx = day.close.div(day.prev_close).cumprod()
    for n in (5,20):
        day[f"ma{n}"] = idx.rolling(n).mean().shift()
    data = day.loc["2026-01-05":"2026-08-18"].drop(columns=day.columns.intersection(["volume"]))
    assert data.tradable.eq(1).all() and data.index.equals(minute.index)
    data = data.join(minute[["confirm","fill","volume"]],validate="one_to_one")
    assert data.ma20.notna().all() and data.volume.gt(0).all()
    for col in ("confirm","fill"):
        assert data[col].between(data.low,data.high).all()
    books, results = [], []
    for label, window, slip in [("original",0,.0005),("selected",lock["selected"],.0005),
                                ("stress",lock["selected"],.001)]:
        book = simulate("300308",data,window,slip=slip)
        book["model"] = label
        check = audit_book(data,book,window)
        m = metrics(book,100000)
        with_cash = book.nav + 100000
        results.append(dict(model=label,days=len(book),window=window,**m,
                            with_cash_final=with_cash.iloc[-1],with_cash_net=with_cash.iloc[-1]/200000-1,
                            with_cash_dd=(with_cash/with_cash.cummax().clip(lower=200000)-1).min(),
                            trailing_sells=check["trailing_exits"],raises=check["raises"]))
        books.append(book)
    entries = pd.concat(books)
    entries.to_csv(HERE/"accounts.csv",index=False)
    pd.DataFrame(results).to_csv(HERE/"summary.csv",index=False)
    print(pd.DataFrame(results).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

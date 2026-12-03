"""Verify the training seal, replay the two test stocks and reconcile baseline accounts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..round15.validate import panel
from ..round15.train.train import metrics
from .engine import simulate


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def main():
    lock = json.loads((ROOT/"train/lock.json").read_bytes())
    for path, digest in lock["sha256"].items():
        assert hashlib.sha256((PROJECT/path).read_bytes()).hexdigest() == digest, path
    challenger, chosen = lock["challenger"], lock["selected"]
    assert challenger in (3,5) and chosen in (0,challenger)
    books = []
    for code, exchange in (("300308","sz"), ("688825","sh")):
        frame = panel(code, exchange)
        for alert, entry in ((False,"all"),(True,"overseas")):
            for role, window, slip in [("prior",0,.0005),("challenger",challenger,.0005),
                                       ("selected",chosen,.0005),("stress",chosen,.001)]:
                books.append(simulate(code,frame,window,alert,slip).assign(model=f"{entry}_{role}",window=window))
    ledger = pd.concat(books,ignore_index=True)
    prior = pd.read_csv(PROJECT/"round15/accounts.csv",dtype={"code":str},parse_dates=["date"])
    prior = prior[prior.model.str.endswith("_prior")]
    both = prior.merge(ledger,on=["model","code","date"],validate="one_to_one")
    assert len(both) == len(prior)
    for field in ("order","shares","cash","costs","nav"):
        np.testing.assert_allclose(both[field+"_x"],both[field+"_y"],rtol=0,atol=1e-7)
    results=[]
    for name, group in ledger.groupby("model"):
        m=metrics(group,200000)
        results.append(dict(model=name,window=int(group.window.iloc[0]),days=group.date.nunique(),
                            trailing_sells=int(group.reason.eq("trailing").sum()),**m))
    ledger.to_csv(ROOT/"accounts.csv",index=False)
    ledger[ledger.order.ne(0)].to_csv(ROOT/"fills.csv",index=False)
    table = pd.DataFrame(results)
    table.to_csv(ROOT/"validation.csv",index=False)
    print(table.drop(columns=["final_shares","tax","dividends"]).round(5).to_string(index=False))


if __name__ == "__main__":
    main()

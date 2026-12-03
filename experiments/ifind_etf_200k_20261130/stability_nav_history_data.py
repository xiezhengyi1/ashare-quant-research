"""Archive the historical daily unit NAV for the pre-2026 ETF universe."""

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd

from .stability_broad_v7 import OUT as ORIGINAL
from .stability_new_listings_data import OUT as EXPANDED
from .stability_v2_data import SPAN


OUT = EXPANDED.parent/"fund_nav_history"
CHINA = timezone(timedelta(hours=8))


def fetch(code,left,right,folder):
    ticker = code.split(".")[0]
    address = f"https://fund.eastmoney.com/pingzhongdata/{ticker}.js"
    path = folder/f"{code}.json"
    if not path.exists():
        raw = subprocess.run(["curl.exe","-fsS","--max-time","20","-A","Mozilla/5.0",address],
                             capture_output=True,check=True).stdout
        identity = re.search(rb'var\s+fS_code\s*=\s*["\'](\d{6})["\']',raw)
        assert identity and identity[1].decode()==ticker, code
        found = re.search(rb"Data_netWorthTrend\s*=\s*(\[.*?\]);",raw,re.S)
        assert found, code
        history = json.loads(found[1])
        rows = []
        for row in history:
            day = datetime.fromtimestamp(row["x"]/1000,tz=CHINA).date().isoformat()
            if left<=day<=right:
                rows.append(dict(date=day,unit_nav=row["y"],distribution_note=row["unitMoney"]))
        path.write_text(json.dumps(dict(code=code,span=[left,right],source=address,rows=rows),ensure_ascii=False),
                        encoding="utf-8")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["code"]==code and data["span"]==[left,right] and data["source"]==address
    return pd.DataFrame(data["rows"],columns=["date","unit_nav","distribution_note"]).assign(code=code)


def main():
    left,right = SPAN["train"]
    universe = sorted(set(json.loads((ORIGINAL/"train_codes.json").read_text())) |
                      set(json.loads((EXPANDED/"train_new_codes.json").read_text())))
    archive = OUT/"raw_train"
    archive.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch,code,left,right,archive) for code in universe]
        prices = pd.concat([item.result() for item in futures],ignore_index=True)
    assert prices.date.between(left,right).all() and prices.unit_nav.gt(0).all()
    assert not prices.duplicated(["code","date"]).any()
    market = pd.read_csv(EXPANDED/"train_bars.csv",header=[0,1],index_col=0)
    traded = market["close"].rename_axis(index="date",columns="code").stack().dropna().rename("close")
    check = traded.reset_index().merge(prices,on=["code","date"],how="left",validate="one_to_one")
    coverage = check.groupby("code").agg(traded_rows=("close","size"),nav_rows=("unit_nav","count"))
    coverage["share"] = coverage.nav_rows/coverage.traded_rows
    prices.sort_values(["date","code"]).to_csv(OUT/"training_unit_nav.csv",index=False)
    coverage.to_csv(OUT/"training_nav_coverage.csv")
    print(f"{len(universe)} ETF codes, {len(prices)} dated NAV rows, "
          f"{check.unit_nav.notna().sum()} of {len(check)} traded rows matched")
    print(coverage.nsmallest(8,"share").to_string())


if __name__=="__main__":
    main()

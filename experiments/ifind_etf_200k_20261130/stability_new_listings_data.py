"""Collect pre-2026 trading history for ETFs listed in 2024 and 2025."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .stability_broad_v7 import OUT as MARKET
from .stability_listings_sse import OUT as LISTINGS
from .stability_v2_data import SPAN


OUT = MARKET.parent / "listed_2024_2025_v12"
FIELDS = ["day","open","high","low","close","volume"]


def quote(code,directory,start,end):
    ticker,exchange = code.split(".")
    dest = directory/f"{code}.json"
    url = ("https://quotes.sina.cn/cn/api/jsonp.php/var%20s=/CN_MarketDataService.getKLineData?"
           f"symbol={exchange.lower()}{ticker}&scale=240&ma=no&datalen=720")
    if not dest.exists():
        received = subprocess.run(["curl.exe","-fsS","--max-time","25","-A","Mozilla/5.0",url],
                                  capture_output=True,check=True).stdout.decode("utf-8")
        data = json.loads(received[received.index("["):received.rindex("]")+1])
        rows = [r for r in data if start <= r["day"] <= end]
        dest.write_text(json.dumps(dict(code=code,url=url,stage=[start,end],rows=rows)),encoding="utf-8")
    stored = json.loads(dest.read_text(encoding="utf-8"))
    assert stored["code"]==code and stored["url"]==url and stored["stage"]==[start,end]
    prices = pd.DataFrame(stored["rows"],columns=FIELDS)
    assert prices.day.between(start,end).all() and prices.day.is_unique
    if prices.empty:
        return prices.rename(columns={"day":"date"}).assign(code=code)
    period = prices["day"]
    data = prices.drop(columns="day").astype(float)
    assert data[["open","high","low","close"]].gt(0).all().all() and data.volume.ge(0).all()
    assert data.high.ge(data[["open","close"]].max(axis=1)).all()
    assert data.low.le(data[["open","close"]].min(axis=1)).all()
    return data.assign(code=code,date=period).loc[data.volume.gt(0)]


def stage_prices(stage, universe, calendar):
    archive = OUT/f"raw_{stage}"
    archive.mkdir(parents=True,exist_ok=True)
    start,end = SPAN[stage]
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(quote,c,archive,start,end) for c in universe]
        daily = pd.concat([j.result() for j in jobs],ignore_index=True)
    assert not daily.duplicated(["code","date"]).any() and daily.date.isin(calendar).all()
    return daily.sort_values(["date","code"])


def training_quotes():
    initial = json.loads((MARKET/"train_codes.json").read_text(encoding="utf-8"))
    catalogue = pd.read_csv(LISTINGS/"first_listing_disclosures.csv")
    fresh = catalogue.loc[catalogue.publication.between(*SPAN["train"]) & ~catalogue.code.isin(initial)]
    calendar = pd.read_csv(MARKET/"train_bars.csv",header=[0,1],index_col=0,parse_dates=True).index
    daily = stage_prices("train",fresh.code,calendar.strftime("%Y-%m-%d"))
    coverage = daily.groupby("code").date.agg(sessions="size",first="min",last="max")
    coverage = fresh[["code","publication","TITLE","link"]].merge(coverage,on="code",how="left",validate="one_to_one")
    coverage["sessions"] = coverage.sessions.fillna(0).astype(int)
    assert coverage.loc[coverage.sessions.gt(0),"first"].ge(
        coverage.loc[coverage.sessions.gt(0),"publication"]).all()
    coverage.to_csv(OUT/"train_listing_coverage.csv",index=False)
    daily.to_csv(OUT/"train_new_quotes.csv",index=False)
    print(f"{len(coverage)} candidate codes, {coverage.sessions.gt(0).sum()} traded by training cutoff, {len(daily)} rows")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train_quotes",))
    parser.parse_args()
    training_quotes()

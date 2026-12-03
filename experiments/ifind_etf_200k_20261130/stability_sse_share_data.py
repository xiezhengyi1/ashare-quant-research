"""Archive historical SSE share snapshots and reconcile them to the trading calendar."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

import pandas as pd

from .stability_broad_v7 import OUT as MARKET
from .stability_v2_data import SPAN


OUT = MARKET.parent / "creation_rotation_v8"
PAGE = "https://www.sse.com.cn/market/funddata/volumn/etfvolumn/"
API = "https://query.sse.com.cn/commonQuery.do"


def snapshot(day, directory):
    params = {"isPagination":"true","pageHelp.pageSize":1500,"pageHelp.pageNo":1,
              "pageHelp.beginPage":1,"pageHelp.cacheSize":1,"pageHelp.endPage":1,
              "sqlId":"COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L","STAT_DATE":day}
    url = f"{API}?{urlencode(params)}"
    dest = directory/f"{day}.json.gz"
    if not dest.exists():
        response = subprocess.run(["curl.exe","-fsS","--max-time","20","-e",PAGE,
                                   "-A","Mozilla/5.0",url],check=True,capture_output=True)
        data = json.loads(response.stdout)
        checked(data,day)
        dest.write_bytes(gzip.compress(response.stdout,mtime=0))
    data = json.loads(gzip.decompress(dest.read_bytes()))
    return checked(data,day)


def checked(payload, day):
    result = payload["result"]
    page = payload["pageHelp"]
    assert not payload["actionErrors"] and page["pageCount"]==1 and page["pageNo"]==1, day
    assert result == page["data"] and len(result)==page["total"]==len({r["SEC_CODE"] for r in result}), day
    assert {r["STAT_DATE"] for r in result}=={day}, day
    return result


def archive(stage):
    bars = pd.read_csv(MARKET/f"{stage}_bars.csv",header=[0,1],index_col=0,parse_dates=True)
    codes = sorted(c for c in bars["close"] if c.endswith(".SH"))
    days = bars.index.strftime("%Y-%m-%d")
    assert days.to_series().between(*SPAN[stage]).all()
    directory = OUT/f"raw_{stage}"
    directory.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as queue:
        requests = [(day,queue.submit(snapshot,day,directory)) for day in days]
        sizes = [(day,len(rows),[(day,row["SEC_CODE"]+".SH",float(row["TOT_VOL"])*10000)
                                for row in rows if row["SEC_CODE"]+".SH" in codes])
                 for day,task in requests for rows in [task.result()]]
    records = pd.DataFrame((row for _,_,group in sizes for row in group),columns=["date","code","shares"])
    assert records.shares.gt(0).all()
    assert not records.duplicated(["date","code"]).any()
    observed = records.pivot(index="date",columns="code",values="shares").reindex(index=days,columns=codes)
    coverage = observed.notna().sum().rename("observations")
    coverage.to_csv(OUT/f"{stage}_coverage.csv")
    pd.DataFrame([(day,total,len(items)) for day,total,items in sizes],
                 columns=["date","exchange_total","pool_total"]).to_csv(OUT/f"{stage}_snapshots.csv",index=False)
    records.to_csv(OUT/f"{stage}_shares.csv",index=False)
    print(f"{len(days)} SSE dates, {len(codes)} pool codes, {len(records)} positive observations")
    print(coverage.loc[coverage.lt(len(days))].to_string())


def collect(stage):
    if stage=="validation":
        from .stability_creation_v8 import read_lock

        read_lock()
    archive(stage)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=tuple(SPAN))
    collect(cli.parse_args().stage)

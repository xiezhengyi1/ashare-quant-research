"""Archive historical daily highs and lows without reading validation when training."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .stability_v2_data import ASSETS, ROOT, SPAN


OUT = ROOT/"range_breakout_v5"


def fetch(task):
    code,folder,start,end = task
    ticker,exchange = code.split(".")
    path = folder/f"sina_{code}.json"
    url = ("https://quotes.sina.cn/cn/api/jsonp.php/var%20s=/CN_MarketDataService.getKLineData?"
           f"symbol={exchange.lower()}{ticker}&scale=240&ma=no&datalen=720")
    if not path.exists():
        result = subprocess.run(["curl.exe","-fsS","--max-time","25","-A","Mozilla/5.0",
                                 url],capture_output=True,check=True)
        payload = result.stdout.decode("utf-8")
        rows = json.loads(payload[payload.index("["):payload.rindex("]")+1])
        selected = [row for row in rows if start<=row["day"]<=end]
        path.write_text(json.dumps({"source":url,"partition":[start,end],"rows":selected},
                                   ensure_ascii=False),encoding="utf-8")
    source = json.loads(path.read_text(encoding="utf-8"))
    assert source["partition"]==[start,end]
    frame = pd.DataFrame(source["rows"],columns=["day","open","close","high","low","volume"])
    frame = frame.set_index(pd.to_datetime(frame.pop("day"))).sort_index().astype(float)
    assert frame.index.is_unique and frame.index.min()>=pd.Timestamp(start) and frame.index.max()<=pd.Timestamp(end)
    assert (frame.low>0).all()
    assert (frame.high >= frame[["open","close"]].max(axis=1)).all()
    assert (frame.low <= frame[["open","close"]].min(axis=1)).all()
    return code, frame


def main(stage):
    if stage=="validation":
        from .stability_range_v5 import signature
        lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
        assert lock["sha256"]==signature()
    start,end = SPAN[stage]
    folder = OUT/f"raw_{stage}"
    folder.mkdir(parents=True,exist_ok=True)
    master = pd.read_csv(ROOT/f"{stage}_bars.csv",index_col=0,header=[0,1],parse_dates=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fetch,(code,folder,start,end)) for code in sorted(ASSETS)]
        data = dict(future.result() for future in futures)
    errors, coverage = [], []
    result = {"high":{},"low":{}}
    for code, frame in data.items():
        selected = master.xs(code,axis=1,level=1)
        joint = selected[["open","close"]].dropna().join(frame[["open","close"]],how="left",rsuffix="_ext")
        assert not joint.isna().any().any()
        for field in ("open","close"):
            diffs = (joint[field]-joint[f"{field}_ext"]).abs()
            errors.extend(dict(code=code,date=str(day.date()),field=field,
                               primary=joint.at[day,field],range_source=joint.at[day,f"{field}_ext"])
                          for day in diffs.index[diffs.gt(1e-9)])
        for field in ("high","low"):
            result[field][code] = frame[field].reindex(master.index).where(selected["open"].notna())
        coverage.append(dict(code=code,matched=len(joint),first=str(joint.index.min().date()),
                             last=str(joint.index.max().date())))
    pd.DataFrame(errors,columns=["code","date","field","primary","range_source"]).to_csv(
        OUT/f"{stage}_source_differences.csv",index=False)
    pd.DataFrame(coverage).to_csv(OUT/f"{stage}_coverage.csv",index=False)
    assert not errors, errors[:6]
    matrix = pd.concat({field:pd.DataFrame(subset) for field,subset in result.items()},axis=1)
    matrix.to_csv(OUT/f"{stage}_range.csv")
    print(f"{len(coverage)} ETFs; {sum(row['matched'] for row in coverage)} opens/closes matched.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("partition",choices=SPAN)
    main(parser.parse_args().partition)

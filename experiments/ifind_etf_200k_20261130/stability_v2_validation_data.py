"""Assemble held-back 2026 records from Eastmoney after the research rule is locked."""

import itertools
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .stability_v2 import hashes
from .stability_v2_data import NEW, PRIOR, ROOT, SPAN, distribution


def fetch(job):
    code, raw, adjustment = job
    ticker, exchange = code.split(".")
    dest = raw/f"eastmoney_{code}_{adjustment}.json"
    secid = {"SH":1,"SZ":0}[exchange]
    url = (f"https://push2his.eastmoney.com/api/qt/stock/kline/get?secid={secid}.{ticker}"
           f"&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57"
           f"&klt=101&fqt={adjustment}&beg=20260101&end=20261130")
    if not dest.exists():
        response = subprocess.run(["curl.exe","-fsS","--max-time","25","-A","Mozilla/5.0",
                                   "-e","https://quote.eastmoney.com/",url],check=True,capture_output=True)
        payload = json.loads(response.stdout)
        assert payload["rc"]==0 and payload["data"]["code"] == ticker
        dest.write_text(json.dumps({"source":url,"payload":payload},ensure_ascii=False),encoding="utf-8")
    rows = json.loads(dest.read_text(encoding="utf-8"))["payload"]["data"]["klines"]
    frame = pd.DataFrame([s.split(",") for s in rows],
                         columns=["date","open","close","high","low","lots","amount"])
    frame = frame.set_index(pd.to_datetime(frame.pop("date"))).sort_index().astype(float)
    assert frame.index.is_unique and (frame[["open","close","lots"]]>0).all().all()
    return code,adjustment,frame


def main():
    lock = json.loads((ROOT/"lock.json").read_text(encoding="utf-8"))
    assert lock["sha256"]==hashes()
    raw = ROOT/"raw_validation"
    raw.mkdir(exist_ok=True)
    start,end = SPAN["validation"]
    prior = pd.read_csv(PRIOR/"validation_bars.csv",index_col=0,header=[0,1],parse_dates=True)
    base = json.loads((PRIOR/"validation_actions.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(fetch, args) for args in itertools.product(NEW,[raw],(0,2))]
        action_jobs = [pool.submit(distribution,(code,raw,start,end)) for code in NEW]
        inputs = {(code,adj):table for job in jobs for code,adj,table in [job.result()]}
        corporate = [task.result() for task in action_jobs]
    base["dividends"].extend(item for div,_ in corporate for item in div)
    candidates = [item for _,split in corporate for item in split]
    data = {name:prior[name].copy() for name in ("open","close","volume")}
    observations = []
    coverage = []
    for code in NEW:
        rows, adjusted = inputs[code,0], inputs[code,2]
        assert rows.index.difference(prior.index).empty and rows.index[-1]==prior.index[-1]
        ratio = (adjusted.close/rows.close).dropna()
        jumps = (ratio/ratio.shift()-1).dropna()
        observations.extend({"code":code,"date":str(day.date()),"implied_ratio":float(value+1)}
                            for day,value in jumps[jumps.abs()>.20].items())
        for name in ("open","close"):
            data[name][code] = rows[name].reindex(prior.index)
        data["volume"][code] = rows.lots.reindex(prior.index)*100
        coverage.append(dict(code=code,observations=len(rows),missing=len(prior.index.difference(rows.index))))
    pd.concat(data,axis=1).sort_index(axis=1).to_csv(ROOT/"validation_bars.csv")
    (ROOT/"validation_events_candidates.json").write_text(json.dumps(
        {**base,"provider_split_candidates":candidates,"detected_split_jumps":observations},indent=2),encoding="utf-8")
    print(pd.DataFrame(coverage).to_string(index=False))
    print(json.dumps({"provider_candidates":candidates,"split_jumps":observations},indent=2))


if __name__=="__main__":
    main()

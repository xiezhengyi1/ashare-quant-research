"""Archive publication-dated SSE fund notices for 2024–2025."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

import pandas as pd

from .stability_basis_data import CODES
from .stability_v2_data import ROOT, SPAN


OUT = ROOT / "notice_train"
SOURCE = "https://www.sse.com.cn/disclosure/fund/announcement/index.shtml"
URL = "https://query.sse.com.cn/commonQuery.do"


def fetch(code, page, left, right, *, archive, title="", bulletin_types="", size=50):
    params = {
        "isPagination": "true", "pageHelp.pageSize": size, "pageHelp.pageNo": page,
        "pageHelp.beginPage": page, "pageHelp.endPage": page, "pageHelp.cacheSize": 1,
        "type": "inParams", "sqlId": "COMMON_PL_JJXX_JJGG_NEW_L",
        "TITLE": title, "SECURITY_CODE": code.split(".")[0], "BULLETIN_TYPE": bulletin_types,
        "START_DATE": left, "END_DATE": right, "OTHER_TYPE": "",
    }
    address = f"{URL}?{urlencode(params)}"
    dest = archive/f"{code or f'{left}_{right}_{size}'}_{page:02d}.json"
    if not dest.exists():
        response = subprocess.run(["curl.exe","-fsS","--max-time","20","-e",SOURCE,
                                   "-A","Mozilla/5.0",address],check=True,capture_output=True)
        payload = json.loads(response.stdout)
        assert payload["pageHelp"]["pageNo"] == page and not payload["actionErrors"]
        dest.write_text(json.dumps({"source":address,"payload":payload},ensure_ascii=False),encoding="utf-8")
    archived = json.loads(dest.read_text(encoding="utf-8"))
    assert archived["source"] == address
    payload = archived["payload"]
    assert payload["pageHelp"]["pageNo"] == page and payload["result"] == payload["pageHelp"]["data"]
    return payload


def dated_notices(code, left, right, **params):
    first = fetch(code,1,left,right,**params)
    total = first["pageHelp"]["total"]
    pages = [first] + [fetch(code,p,left,right,**params) for p in range(2,first["pageHelp"]["pageCount"]+1)]
    assert all(p["pageHelp"]["total"] == total for p in pages)
    entries = [e for p in pages for e in p["result"]]
    assert len(entries) == total == len({e["URL"] for e in entries}), code
    assert all(left <= e["SSEDATE"] <= right for e in entries)
    return entries


def collect(code):
    entries = dated_notices(code,*SPAN["train"],archive=OUT/"raw",
                            bulletin_types=",".join(f"reits0{i},fund0{i}" for i in range(1,7)))
    assert all(e["SECURITY_CODE"] == code.split(".")[0] for e in entries)
    return [(code,e["SSEDATE"],e["TITLE"],e["ORG_BULLETIN_TYPE_DESC"],"https://www.sse.com.cn"+e["URL"])
            for e in entries]


def main():
    (OUT/"raw").mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = [e for notices in pool.map(collect,CODES) for e in notices]
    data = pd.DataFrame(records,columns=["code","published","title","type","link"]).sort_values(["published","code","link"])
    data["premium_warning"] = data.title.str.contains("溢价") & data.title.str.contains("风险")
    data["suspension_in_title"] = data.title.str.contains("停牌")
    data["subscription_in_title"] = data.title.str.contains("申购")
    data.to_csv(OUT/"sse_notices_2024_2025.csv",index=False)
    summary = data.groupby("code").agg(notices=("link","size"),premium_warnings=("premium_warning","sum"),
                                       suspensions=("suspension_in_title","sum"),
                                       first=("published","min"),last=("published","max"))
    summary.to_csv(OUT/"coverage.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()

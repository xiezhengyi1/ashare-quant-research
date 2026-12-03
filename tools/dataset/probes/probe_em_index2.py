# -*- coding: utf-8 -*-
"""深挖东财 RPT_INDEX_COMPONENT / RPT_INDEX_TS_COMPONENT 是否含历史（PIT）成分。"""
import json
import requests

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
     "Referer": "https://data.eastmoney.com/"}
BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def go(label, p):
    try:
        r = requests.get(BASE, params=p, headers=H, timeout=30)
        j = r.json()
        if not j.get("success"):
            print(f"[{label}] success=false msg={j.get('message')}")
            return None
        res = j["result"]
        d = res.get("data") or []
        print(f"[{label}] count={res.get('count')} pages={res.get('pages')} n={len(d)}")
        if d:
            print(f"    keys={list(d[0].keys())}")
            print(f"    row0={json.dumps(d[0], ensure_ascii=False)[:300]}")
            print(f"    row-1={json.dumps(d[-1], ensure_ascii=False)[:300]}")
        return res
    except Exception as e:  # noqa: BLE001
        print(f"[{label}] EXC {type(e).__name__}: {e}")
        return None


go("RPT_INDEX_COMPONENT filter 000300 pz500",
   {"reportName": "RPT_INDEX_COMPONENT", "columns": "ALL", "pageNumber": 1, "pageSize": 500,
    "source": "WEB", "client": "WEB", "filter": '(INDEX_CODE="000300")'})

go("RPT_INDEX_COMPONENT 看 000905",
   {"reportName": "RPT_INDEX_COMPONENT", "columns": "ALL", "pageNumber": 1, "pageSize": 5,
    "source": "WEB", "client": "WEB", "filter": '(INDEX_CODE="000905")'})

go("TS COMPONENT SECUCODE=000300.SH",
   {"reportName": "RPT_INDEX_TS_COMPONENT", "columns": "ALL", "pageNumber": 1, "pageSize": 5,
    "source": "WEB", "client": "WEB", "filter": '(SECUCODE="000300.SH")'})

go("TS COMPONENT 无 filter 看是否有 INDEX",
   {"reportName": "RPT_INDEX_TS_COMPONENT", "columns": "ALL", "pageNumber": 1, "pageSize": 3,
    "source": "WEB", "client": "WEB", "sortColumns": "MAXTRADEDATE", "sortTypes": -1})

for rn in ["RPT_INDEX_TS_COMPONENT_HIS", "RPT_INDEX_COMPONENT_HIS", "RPT_INDEX_TS_COMPONENTNEW",
           "RPT_INDEXCONSTITUENT", "RPT_INDEX_WEIGHT"]:
    go(f"try {rn}", {"reportName": rn, "columns": "ALL", "pageNumber": 1, "pageSize": 3,
                     "source": "WEB", "client": "WEB"})

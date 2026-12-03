# -*- coding: utf-8 -*-
"""尝试解锁东方财富 datacenter 的指数成分接口（作为独立于 baostock 的第二源）。"""
import json
import requests

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
     "Referer": "https://data.eastmoney.com/"}
BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get"

variants = [
    ("A reportName+INDEX_CODE", {"reportName": "RPT_INDEX_TS_COMPONENT", "columns": "ALL",
                                 "pageNumber": 1, "pageSize": 20, "source": "WEB", "client": "WEB",
                                 "filter": '(INDEX_CODE="000300")'}),
    ("B 无 filter", {"reportName": "RPT_INDEX_TS_COMPONENT", "columns": "ALL",
                     "pageNumber": 1, "pageSize": 20, "source": "WEB", "client": "WEB"}),
    ("C SECURITY_CODE", {"reportName": "RPT_INDEX_TS_COMPONENT", "columns": "ALL",
                         "pageNumber": 1, "pageSize": 20, "source": "WEB", "client": "WEB",
                         "filter": '(SECURITY_CODE="000300")'}),
    ("D INDEX_CODE 无引号", {"reportName": "RPT_INDEX_TS_COMPONENT", "columns": "ALL",
                             "pageNumber": 1, "pageSize": 20, "source": "WEB", "client": "WEB",
                             "filter": "(INDEX_CODE=000300)"}),
    ("E RPT_INDEX_COMPONENT", {"reportName": "RPT_INDEX_COMPONENT", "columns": "ALL",
                               "pageNumber": 1, "pageSize": 20, "source": "WEB", "client": "WEB"}),
    ("F RPT_INDEX_TS_COMPONENT 带日期", {"reportName": "RPT_INDEX_TS_COMPONENT", "columns": "ALL",
                                         "pageNumber": 1, "pageSize": 20, "source": "WEB",
                                         "client": "WEB",
                                         "filter": '(INDEX_CODE="000300")(TRADE_DATE=\'2020-09-25\')'}),
]
for name, p in variants:
    try:
        r = requests.get(BASE, params=p, headers=H, timeout=25)
        body = r.text[:400].replace("\n", " ")
        print(f"[{name}] status={r.status_code} len={len(r.text)}")
        print(f"    {body}\n")
        try:
            j = r.json()
            if j.get("success") and j.get("result"):
                d = j["result"].get("data") or []
                print(f"    >>> SUCCESS data n={len(d)}; keys={list(d[0].keys()) if d else None}")
                print(f"    >>> sample={json.dumps(d[:2], ensure_ascii=False)[:400]}\n")
        except Exception:  # noqa: BLE001
            pass
    except Exception as e:  # noqa: BLE001
        print(f"[{name}] EXC {type(e).__name__}: {e}\n")

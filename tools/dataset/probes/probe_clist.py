# -*- coding: utf-8 -*-
"""Debug push2.eastmoney.com clist / ulist raw responses."""
import requests

H = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://quote.eastmoney.com/",
    "Accept": "*/*",
}

tests = [
    ("clist push2", "https://push2.eastmoney.com/api/qt/clist/get",
     {"pn": 1, "pz": 5, "po": 1, "np": 1, "fltt": 2, "invt": 2, "fid": "f12",
      "fs": "m:0+t:6", "fields": "f12,f13,f14"}),
    ("ulist push2", "https://push2.eastmoney.com/api/qt/ulist.np/get",
     {"secids": "1.600000,1.600001", "fields": "f12,f13,f14,f2", "fltt": 2, "invt": 2}),
    ("clist push2 82", "https://82.push2.eastmoney.com/api/qt/clist/get",
     {"pn": 1, "pz": 5, "po": 1, "np": 1, "fltt": 2, "invt": 2, "fid": "f12",
      "fs": "m:0+t:6", "fields": "f12,f13,f14"}),
    ("clist push2his", "https://push2his.eastmoney.com/api/qt/clist/get",
     {"pn": 1, "pz": 5, "po": 1, "np": 1, "fltt": 2, "invt": 2, "fid": "f12",
      "fs": "m:0+t:6", "fields": "f12,f13,f14"}),
]
for name, url, p in tests:
    try:
        r = requests.get(url, params=p, headers=H, timeout=20)
        body = r.text[:300].replace("\n", "\\n")
        print(f"[{name}] status={r.status_code} len={len(r.text)} ctype={r.headers.get('content-type')}\n   {body}\n")
    except Exception as e:
        print(f"[{name}] EXC {type(e).__name__}: {e}\n")

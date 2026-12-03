# -*- coding: utf-8 -*-
"""Probe Eastmoney endpoints: delisted codes, latest dates, clist coverage."""
import json
import sys
import time

import requests

KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
CLIST = "https://push2.eastmoney.com/api/qt/clist/get"
ULIST = "https://push2.eastmoney.com/api/qt/ulist.np/get"

H = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://quote.eastmoney.com/",
    "Accept": "*/*",
}


def secid(code):
    if code.upper().startswith("SH"):
        return "1." + code[2:]
    return "0." + code[2:]


def kline(code, fqt=0, beg="19900101", end="20500101", f2="f51,f52,f53,f54,f55,f56,f57", timeout=30):
    p = {
        "secid": secid(code),
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": f2,
        "klt": "101",
        "fqt": str(fqt),
        "beg": beg,
        "end": end,
        "rtntype": "6",
    }
    r = requests.get(KLINE, params=p, headers=H, timeout=timeout)
    return r.status_code, r.json()


def clist(fs, pages=1, pz=100):
    out = []
    for pn in range(1, pages + 1):
        p = {
            "pn": pn, "pz": pz, "po": 1, "np": 1, "fltt": 2, "invt": 2, "fid": "f12",
            "fs": fs, "fields": "f12,f13,f14",
        }
        r = requests.get(CLIST, params=p, headers=H, timeout=30)
        j = r.json()
        d = j.get("data")
        if not d:
            print(f"  clist pn={pn}: NO DATA  keys={list(j.keys())} rc={j.get('rc')}")
            break
        items = d.get("diff") or []
        out.extend(items)
        if len(out) >= d.get("total", 0):
            break
    return out


print("=== 1. delisted / old codes via kline ===")
for c in ["SH600000", "SH600005", "SH600001", "SZ000003", "SZ000013", "SH600002", "SZ300001", "SH688001", "SH605001", "SZ003001"]:
    try:
        sc, j = kline(c, 0)
        d = j.get("data")
        if d is None:
            print(f"{c:10s} rc={j.get('rc')} data=None")
        else:
            kl = d.get("klines") or []
            print(f"{c:10s} rc={j.get('rc')} name={d.get('name')} mkt={d.get('market')} n={len(kl)} first={kl[0][:10] if kl else '-'} last={kl[-1][:10] if kl else '-'}")
    except Exception as e:
        print(f"{c:10s} EXC {type(e).__name__}: {e}")
    time.sleep(0.1)

print("\n=== 2. latest dates SH600000 (fqt=0) ===")
sc, j = kline("SH600000", 0)
kl = j["data"]["klines"]
for row in kl[-4:]:
    print("   ", row)
print("   total", len(kl))

print("\n=== 3. fqt=2 head/tail SH600000 ===")
sc, j2 = kline("SH600000", 2)
kl2 = j2["data"]["klines"]
print("   first:", kl2[0])
print("   last :", kl2[-1])
print("   n=", len(kl2))

print("\n=== 4. clist board counts ===")
boards = {
    "sz_main(m:0+t:6)": "m:0+t:6",
    "chinext(m:0+t:80)": "m:0+t:80",
    "sh_main(m:1+t:2)": "m:1+t:2",
    "star(m:1+t:23)": "m:1+t:23",
    "bj(m:0+t:81+s:2048)": "m:0+t:81+s:2048",
    "all4": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
    "all5": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048",
}
for name, fs in boards.items():
    try:
        items = clist(fs, pages=200, pz=100)
        codes = sorted({i["f12"] for i in items})
        print(f"{name:22s} n={len(codes):5d} sample={codes[:3]} last={codes[-3:]}")
    except Exception as e:
        print(f"{name:22s} EXC {type(e).__name__}: {e}")

print("\n=== 5. does a delisted code appear in clist all4? ===")
items = clist("m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23", pages=200, pz=100)
codes = {i["f12"] for i in items}
for c in ["600005", "600001", "000003"]:
    print(f"   {c} in all4: {c in codes}")

print("\n=== 6. ulist batch probe (existence check) ===")
secids = ",".join(f"1.{c}" for c in ["600000", "600001", "600005", "600002", "688999"])
try:
    r = requests.get(ULIST, params={"secids": secids, "fields": "f12,f13,f14,f2", "fltt": 2, "invt": 2},
                     headers=H, timeout=30)
    print("   status", r.status_code, r.text[:400])
except Exception as e:
    print("   EXC", type(e).__name__, e)
print("DONE")

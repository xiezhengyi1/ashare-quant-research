# -*- coding: utf-8 -*-
"""诊断 push2his SSL 失败原因：session keep-alive vs 裸 requests.get。"""
import time
import requests

URL = ("https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.600000&fields1=f1,f2,f3"
       "&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt=0&beg=19900101&end=20500101")
H1 = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
      "Referer": "https://quote.eastmoney.com/"}
H2 = dict(H1, Connection="close")


def try_call(label, fn, n=3):
    ok = 0
    for i in range(n):
        t0 = time.time()
        try:
            r = fn()
            ok += 1
            print(f"  [{label}] #{i+1} OK status={r.status_code} len={len(r.text)} {time.time()-t0:.2f}s")
        except Exception as e:
            print(f"  [{label}] #{i+1} FAIL {type(e).__name__}: {str(e)[:140]} {time.time()-t0:.2f}s")
        time.sleep(0.3)
    print(f"  [{label}] => {ok}/{n} ok\n")


print("A. 裸 requests.get (no session, keep-alive default)")
try_call("bare", lambda: requests.get(URL, headers=H1, timeout=30))

print("B. 裸 requests.get + Connection: close")
try_call("bare-close", lambda: requests.get(URL, headers=H2, timeout=30))

print("C. Session keep-alive, 连续 3 次")
s = requests.Session(); s.headers.update(H1)
try_call("session", lambda: s.get(URL, timeout=30))
s.close()

print("D. Session + Connection: close")
s2 = requests.Session(); s2.headers.update(H2)
try_call("sess-close", lambda: s2.get(URL, timeout=30))
s2.close()

print("E. 裸 requests.get, 10 次连续（测限速）")
ok = 0
t0 = time.time()
for i in range(10):
    try:
        r = requests.get(URL, headers=H1, timeout=30)
        ok += 1
    except Exception as e:
        print("   fail", i, type(e).__name__, str(e)[:100])
print(f"  => {ok}/10 ok in {time.time()-t0:.2f}s")
